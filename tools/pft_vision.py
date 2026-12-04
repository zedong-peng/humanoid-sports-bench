"""Frozen project vision policies in the PFT, using their published observation interfaces."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np


INSTRUCTIONS = {
    "pullup": ("Perform as many strict dead-hang pull-ups as you can on the overhead bar. "
               "Use both hands, raise your chin above the bar and return to straight arms for each repetition."),
    "pushup": ("Perform as many full push-ups as you can in two minutes. Keep hands and feet on the floor, "
               "lower your upper arms to horizontal and return to full arm extension."),
    "plank": ("Hold a straight forearm plank with both forearms, both hands and both sets of toes on the floor."),
    "run3mi": ("Run the level course from the start line along positive world X, pass the far turn line, "
               "turn around and return to the starting line to finish three miles."),
}


@contextmanager
def vision_policy(family, env, folder, phase, *, worker_threads=4):
    from tools.pickup_policies import FILES, VIRAL_REV, Viral, sha256, verify_assets
    adapter_hash=sha256(Path(__file__))

    if family == "viral":
        verify_assets("viral",folder,False)
        policy=Viral(folder,env.robot.joint_names)
        metadata={"revision":VIRAL_REV,"pft_adapter_sha256":adapter_hash,
                  "original_adapter_sha256":sha256(Path(__file__).with_name("pickup_policies.py")),"input":"160x120 head RGB and proprioception, three-frame image delay",
                  "file_sha256":{n:row[1] for n,row in FILES["viral"].items()}}
        frames=hashlib.sha256()
        actions=hashlib.sha256()
        calls=0

        def infer(obs):
            nonlocal calls
            output=policy(obs)
            calls+=1
            frames.update(obs["rgb"].tobytes())
            actions.update(np.ascontiguousarray(output,dtype=np.float32).tobytes())
            return output
        try:
            yield infer,metadata
        finally:
            metadata.update(calls=calls,walk_steps=policy.walk_steps,rgb_stream_sha256=frames.hexdigest(),
                            action_stream_sha256=actions.hexdigest())
        return

    if family != "groot17":
        raise ValueError(f"Unknown public vision policy {family}")
    from tools.evaluate_groot import ArenaG1, GrootController, WBC_DIGESTS, read_reply
    base=Path(folder).resolve()
    script=Path(__file__).with_name("groot_worker.py")
    worker=subprocess.Popen([str(base/"env/bin/python"),str(script),"--checkpoint",str(base/"checkpoint"),
        "--qwen-config",str(base/"qwen-config"),"--device","cpu","--threads",str(worker_threads)],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
        env={**os.environ,"PYTHONPATH":str(base/"source"),"HF_HUB_OFFLINE":"1",
             "NO_ALBUMENTATIONS_UPDATE":"1","CUDA_VISIBLE_DEVICES":""})
    try:
        worker_report=read_reply(worker)
        bridge=ArenaG1(env.robot.joint_names,base/"wbc")
        controller=GrootController(worker,bridge,lambda:env.image("c1/head_camera",640,480),"",0)
        metadata={"worker":worker_report,"pft_adapter_sha256":adapter_hash,
                  "original_adapter_sha256":sha256(Path(__file__).with_name("evaluate_groot.py")),"homie_sha256":WBC_DIGESTS,"instructions":[],
                  "chunks":controller.chunks,"input":"head RGB 640x480, language, upper-body state and HOMIE proprioception"}
        last_phase=None
        calls=0
        output_digest=hashlib.sha256()

        def infer(obs):
            nonlocal calls,last_phase
            current=phase()
            if current!=last_phase:
                if current=="recovery":
                    upcoming=env.events[env.stage]
                    instruction="Recover for five minutes and prepare for the next event. "+INSTRUCTIONS[upcoming]
                else:
                    instruction=INSTRUCTIONS[current]
                controller.buffer.clear()
                controller.instruction=instruction
                metadata["instructions"].append({"control_step":calls,"phase":current,"text":instruction})
                last_phase=current
            new_chunk=not controller.buffer
            output=controller(obs)
            if new_chunk:
                controller.chunks[-1]["step"]=calls
            calls+=1
            output_digest.update(np.ascontiguousarray(output,dtype=np.float32).tobytes())
            return output

        try:
            yield infer,metadata
        finally:
            metadata.update(calls=calls,homie_walk_steps=bridge.walk_steps,action_stream_sha256=output_digest.hexdigest())
    finally:
        if worker.stdin is not None:
            worker.stdin.close()
        if worker.wait()!=0:
            raise RuntimeError("The GR00T CPU worker failed")
