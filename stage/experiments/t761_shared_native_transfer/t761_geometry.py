"""Conservative static-world cylinder bounds, verified against fresh compiler.

No physical integration. Keep existing BVH topology; refit its boxes from all
world leaves after position/radius edits. It need not be the optimum tree.
"""
import math
import numpy as np
import mujoco


def refit_world(model,changed):
    assert mujoco.__version__=='3.9.0'
    for i in changed:
        assert model.geom_bodyid[i]==0 and model.geom_type[i]==mujoco.mjtGeom.mjGEOM_CYLINDER
        assert np.array_equal(model.geom_quat[i],np.array([1.,0.,0.,0.]))
        r,h=model.geom_size[i,:2]
        model.geom_rbound[i]=math.sqrt(r*r+h*h)
        model.geom_aabb[i]=[0.,0.,0.,r,r,h]
    adr=int(model.body_bvhadr[0]);num=int(model.body_bvhnum[0]);assert adr>=0 and num>0
    visited=set()
    def visit(local):
        assert 0<=local<num and local not in visited
        visited.add(local);node=adr+local;children=model.bvh_child[node];g=int(model.bvh_nodeid[node])
        if (children==-1).all():
            assert g>=0 and model.geom_bodyid[g]==0
            # An unchanged leaf keeps its original compiler box, including
            # plane/mesh orientation and any original compiler padding.
            if g in changed:
                model.bvh_aabb[node,:3]=model.geom_pos[g]
                model.bvh_aabb[node,3:]=model.geom_aabb[g,3:]
        else:
            boxes=[visit(int(v)) for v in children if v>=0];assert len(boxes)==2
            low=np.minimum(*(b[:3]-b[3:] for b in boxes));high=np.maximum(*(b[:3]+b[3:] for b in boxes))
            model.bvh_aabb[node,:3]=(low+high)*.5;model.bvh_aabb[node,3:]=(high-low)*.5
            # Outward rounding prevents tiny floating point under-coverage.
            model.bvh_aabb[node,3:]=np.nextafter(model.bvh_aabb[node,3:],np.inf)
        return model.bvh_aabb[node].copy()
    visit(0);assert len(visited)==num
    # Every changed cylinder must have an updated static leaf.
    assert set(changed)<={int(model.bvh_nodeid[adr+i]) for i in visited if (model.bvh_child[adr+i]==-1).all()}


def apply_layout(model,rule):
    ids={model.geom(i).name:i for i in range(model.ngeom)};changed=[]
    for row in rule['circles']:
        i=ids[row['name']];assert np.array_equal(model.geom_pos[i],np.asarray(row['original_pos']))
        assert np.array_equal(model.geom_size[i],np.asarray(row['original_size']))
        model.geom_pos[i]=row['position'];model.geom_size[i]=row['size'];changed.append(i)
    refit_world(model,changed)
    return changed


def selftest():
    def xml(x,r):
        return f'<mujoco><option gravity="0 0 0"/><worldbody><geom name="circle" type="cylinder" pos="{x} 0 .6" size="{r} .6"/><geom name="fixed" type="box" pos="-2 3 .3" size=".2 .3 .3"/><body pos="3 0 .6"><freejoint/><geom name="probe" type="sphere" size=".04" mass="1"/></body></worldbody></mujoco>'
    a=mujoco.MjModel.from_xml_string(xml(1,.2));b=mujoco.MjModel.from_xml_string(xml(1.24,.31))
    g=a.geom('circle').id;a.geom_pos[g,0]=1.24;a.geom_size[g,0]=.31;refit_world(a,[g])
    for field in ['geom_pos','geom_size','geom_rbound','geom_aabb']:
        assert np.array_equal(getattr(a,field),getattr(b,field)),field
    assert np.max(abs(a.bvh_aabb[0]-b.bvh_aabb[0]))<1e-12
    unchanged=mujoco.MjModel.from_xml_string(xml(1,.2));old=unchanged.bvh_aabb.copy();refit_world(unchanged,[])
    assert np.max(abs(old-unchanged.bvh_aabb))<1e-12
    outcomes=[]
    for x,expected in [(1.24+.31+.04-.001,True),(1.24+.31+.04+.001,False)]:
        rows=[]
        for m in [a,b]:
            d=mujoco.MjData(m);d.qpos[0]=x;mujoco.mj_forward(m,d)
            contact=any({int(c.geom1),int(c.geom2)}=={m.geom('circle').id,m.geom('probe').id} for c in d.contact[:d.ncon])
            assert contact==expected;rows.append(contact)
            gid=np.array([-1],np.int32)
            distance=mujoco.mj_ray(m,d,np.array([0.,0.,.6]),np.array([1.,0.,0.]),None,1,1,gid)
            assert gid[0]==m.geom('circle').id and abs(distance-(1.24-.31))<1e-12
            assert d.time==0
        outcomes.append(rows)
    return dict(state='PASS',version=mujoco.__version__,new_native=0,compiled_geometry_exact=True,
        refit_topology_is_original=True,root_box_compiler_equal_to_1e_12=True,contact_inside_outside=outcomes,
        ray_surface_exact=True,unchanged_control=True)
