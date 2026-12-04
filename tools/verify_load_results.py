"""Summarize the archived free-base equilibrium checks and verify the numerical certificates."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def summarize(files):
    from sports_bench.gym.aft import ArmyAFT
    with ArmyAFT(channels=()) as arena:
        motor_names=arena.robot.joint_names
    manifest=json.loads(Path('standards/g1-joint-effort.json').read_text())
    solver=hashlib.sha256(Path('tools/whole_body_equilibrium.py').read_bytes()).hexdigest()
    results={}
    for filename in files:
        data=json.loads(gzip.decompress(filename.read_bytes()))
        if data['solver_sha256']!=solver:
            raise ValueError(f'{filename} differs from the archived equilibrium solver')
        event=data['event']
        entry=results.setdefault(event,dict(weight_N=data['weight_N'],scene_sha256=data['scene_sha256'],
                   archives={},configurations=0,geometry_admitted=0,outer_solved=0,outer_unknown=0,
                   outer_infeasible=0,load_supported_inner=0,full_load_survives_outer=0,maximum_outer=None,
                   maximum_inner=None,measured_grasp_snapshots=0))
        if entry['scene_sha256']!=data['scene_sha256']:
            raise ValueError('Aggregate each venue revision separately')
        entry['archives'][filename.name]=hashlib.sha256(filename.read_bytes()).hexdigest()
        for row in data['postures']:
            entry['configurations']+=1
            entry['measured_grasp_snapshots']+=row['phase']=='measured_grasp'
            if not row['valid_contact_geometry']:
                continue
            entry['geometry_admitted']+=1
            upper=row.get('outer',{})
            lower=row.get('inner',{})
            if upper.get('status')=='upper_bound':
                entry['outer_solved']+=1
                entry['full_load_survives_outer']+=upper['fraction']>=1.-1e-7
                peak=entry['maximum_outer']
                if peak is None or upper['fraction']>peak['fraction']:
                    entry['maximum_outer']={k:row[k] for k in ('source','index','phase','t')}
                    entry['maximum_outer']['fraction']=upper['fraction']
            elif upper.get('status')=='infeasible':
                entry['outer_infeasible']+=1
            else:
                entry['outer_unknown']+=1
            if lower.get('status')!='feasible_inner':
                continue
            if lower['cone_excess_N']>1e-6 or lower['equilibrium_residual']>1e-5 or lower['support_polygon_margin_m']< -1e-6:
                raise ValueError('Equilibrium, elliptic cone or support polygon violated')
            if upper.get('fraction',1.)+1e-6<lower['fraction']:
                raise ValueError('Inner load exceeds outer bound')
            # The 29 native joints precede the four slide actuators in the field's order.
            for name,effort in zip(motor_names,lower['efforts'],strict=True):
                limit=28. if '_jaw_' in name else min(manifest[k]['effort_Nm'][name] for k in ('urdf','mjcf'))
                if abs(effort)>limit+1e-5:raise ValueError(f'Torque or jaw force exceeded for {name}')
            entry['load_supported_inner']+=lower['fraction']>=1.-1e-7
            peak=entry['maximum_inner']
            if peak is None or lower['fraction']>peak['fraction']:
                entry['maximum_inner']=dict(source=row['source'],index=row['index'],phase=row['phase'],fraction=lower['fraction'])
    # Pure inner-face squeeze, away from the slide end stops. Transverse forces on both pads
    # lie in a common tangent plane, and the two normal forces have opposite signs.
    jaw_limit=28.+.019*9.81
    mu=1.05
    single_hand=jaw_limit*max((1.+mu**2)**.5,2*mu)
    return dict(events=results,side_pinch=dict(each_pad_normal_limit_N=jaw_limit,
        one_hand_arbitrary_orientation_bound_N=single_hand,two_hand_bound_N=2*single_hand,
        valid_for='Only opposing flat inner faces, no slide end stop, palm or edge bearing.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archives',type=Path,nargs='+')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.write_text(json.dumps(summarize(args.archives),indent=2,allow_nan=False)+'\n')
