import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from rgbd_geometry import Frame,fit_cube,extract,color_mask,Detection,isolate_cube_cloud
from rgbd_policy import robot_input,rebuild,Tracker,actor_obs,History,VelocityKF
from eval_rgbd_sac import Policy,metrics,paired


def synth(center,origin,side=.04,rotation=None,occlude=False):
    """Analytic ray-box intersection in axial depth coordinates, independent of fit."""
    h,w=240,320; near=.01;top=near*np.tan(np.deg2rad(45)/2);bottom=-top
    origin=np.asarray(origin,float);forward=np.array([.58,.03,.47])-origin;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,0,1.]);right/=np.linalg.norm(right);up=np.cross(right,forward)
    y,x=np.indices((h,w));rx=((x+.5)/w-.5)*(top-bottom)*w/h/near;ry=(top-(y+.5)/h*(top-bottom))/near
    rays=forward+rx[...,None]*right+ry[...,None]*up
    rot=np.eye(3) if rotation is None else rotation
    o=(origin-center)@rot; dirs=rays@rot
    with np.errstate(divide='ignore',invalid='ignore'):
        t0=(-side/2-o)/dirs;t1=(side/2-o)/dirs
    enter=np.max(np.minimum(t0,t1),axis=2);exit=np.min(np.maximum(t0,t1),axis=2);hit=(enter>near)&(exit>=enter)&np.isfinite(enter)
    if occlude:hit&=x<w//2
    depth=np.where(hit,enter,2.).astype(np.float32);rgb=np.full((h,w,3),120,np.uint8);rgb[hit]=[25,65,210]
    return Frame(rgb,depth,origin,forward,up,near,top,bottom)


def detect(center,rot=None,occlude=False):
    frames=[synth(center,o,rotation=rot,occlude=occlude) for o in ([.58,.57,.95],[.15,-.38,.92])]
    return fit_cube([extract(f,.40,'blue') for f in frames],[f.origin for f in frames])


def obs():
    r=np.zeros(30,np.float32);r[21:24]=[.58,0,.54];r[27]=.04;r[28]=.1
    return rebuild(r,np.array([.58,0,.42]),np.zeros(3),[1,0,0],[0,0],np.array([.58,.06]))

class GeometryTests(unittest.TestCase):
    def test_backprojection_pixel_center_and_axes(self):
        f=Frame(np.zeros((3,3,3),np.uint8),np.ones((3,3)),np.array([0,0,1]),np.array([0,0,-1]),np.array([0,1,0]),.1,.1,-.1)
        p=f.backproject(np.ones((3,3),bool));np.testing.assert_allclose(p[4],[0,0,0]);self.assertLess(p[0,0],0);self.assertGreater(p[0,1],0)
    def test_nominal_random_centers(self):
        rng=np.random.default_rng(17);errs=[]
        for _ in range(20):
            c=np.r_[np.array([.58,0])+rng.uniform(-.04,.04,2),.42];d=detect(c);self.assertIsNotNone(d.position,d);errs.append(np.linalg.norm(d.position-c))
        self.assertLess(max(errs),.003)
    def test_rotated_lifted_cube(self):
        from scipy.spatial.transform import Rotation
        for angles in ([0,0,35],[8,12,-25],[25,15,75]):
            c=np.array([.60,.03,.51]);d=detect(c,Rotation.from_euler('xyz',angles,degrees=True).as_matrix());self.assertIsNotNone(d.position,d);self.assertLess(np.linalg.norm(d.position-c),.004)
    def test_background_clusters_removed_before_cube_fit(self):
        c=np.array([.568,-.03,.42]);fs=[synth(c,o) for o in ([.58,.57,.95],[.15,-.38,.92])]
        clouds=[]
        for f in fs:
            q=extract(f,.40,'blue');self.assertGreater(len(q),30)
            # Contamination far from the cube; old global extent rejects.
            rng=np.random.default_rng(99)
            noise=np.c_[rng.uniform(.31,.45,60),rng.uniform(-.04,.04,60),rng.uniform(.55,.72,60)]
            mixed=np.concatenate([q,noise]);self.assertGreater(np.linalg.norm(np.quantile(mixed,.95,axis=0)-np.quantile(mixed,.05,axis=0)),.09)
            clean=isolate_cube_cloud(mixed);self.assertEqual(len(clean),len(q));clouds.append(clean)
        d=fit_cube(clouds,[f.origin for f in fs]);self.assertIsNotNone(d.position,d);self.assertLess(np.linalg.norm(d.position-c),.003)
    def test_ambiguous_equal_clusters_rejected(self):
        x,y=np.meshgrid(np.linspace(0,.04,15),np.linspace(0,.04,15));q=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        self.assertEqual(len(isolate_cube_cloud(np.concatenate([q,q+[.15,0,0]]))),0)
    def test_large_connected_background_rejected(self):
        x,y=np.meshgrid(np.linspace(0,.20,50),np.linspace(0,.20,50));q=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        self.assertEqual(len(isolate_cube_cloud(q)),0)
    def test_single_plane_rejected(self):
        xy=np.stack(np.meshgrid(np.linspace(-.02,.02,25),np.linspace(-.02,.02,25)),axis=-1).reshape(-1,2);p=np.c_[xy,np.ones(len(xy))*.02];d=fit_cube([p],[np.array([0,0,1])]);self.assertIsNone(d.position);self.assertEqual(d.rank,1)
    def test_mask(self):
        im=np.array([[[30,50,210],[200,40,20],[130,130,130]]],np.uint8);np.testing.assert_array_equal(color_mask(im,'blue'),[[1,0,0]]);np.testing.assert_array_equal(color_mask(im,'chromatic'),[[1,1,0]])
    def test_empty_mask(self):
        f=synth(np.array([.58,0,.42]),[.58,.57,.95]);f.rgb[:]=120;self.assertEqual(len(extract(f,.4,'blue')),0)

class PolicyTests(unittest.TestCase):
    def test_full_rebuild_no_leak(self):
        x=obs();z=x.copy();z[27:38]=999;z[40:42]=1;z[43:46]=1
        args=(np.array([.58,0,.42]),np.array([.1,0,0]),np.array([1,0,0]),np.array([0,0]),np.array([.58,.06]))
        for mode in ('full_zero','full_kf','full_command'):
            np.testing.assert_array_equal(actor_obs(mode,x,robot_input(x),*args),actor_obs(mode,z,robot_input(z),*args))
    def test_position_only(self):
        x=obs();y=actor_obs('position',x,robot_input(x),np.array([.60,.01,.43]),np.ones(3),[0,1,1],[1,1],np.array([.58,.06]));np.testing.assert_array_equal(y[30:33],x[30:33]);np.testing.assert_array_equal(y[38:],x[38:]);np.testing.assert_allclose(y[36:38],[-.02,.05],atol=1e-7)
    def test_tracking_bounded_loss(self):
        t=Tracker(.04,.4,max_missing=2);r=robot_input(obs());d=Detection(np.array([.58,0,.42]),100,3,0.,'measured');lost=Detection(None,0,0,None,'lost');R=np.eye(3);g=np.array([0,0,-.12]);t.step(d,r,R,g);r[21]+=.01
        p,_,_,_,s=t.step(lost,r,R,g);self.assertEqual(s,'hand_tracking');self.assertAlmostEqual(p[0],.59,places=6);t.step(lost,r,R,g);self.assertIsNone(t.step(lost,r,R,g)[0]);self.assertIsNotNone(t.step(d,r,R,g)[0])
    def test_history(self):
        h=History(5);start=np.array([.58,0,.42]);
        for _ in range(4):self.assertEqual(h.update(start+[0,0,.05],start,[0,1,1])[0],0)
        np.testing.assert_array_equal(h.update(start+[0,.04,.05],start,[0,1,1]),[1,1]);np.testing.assert_array_equal(h.update(start,start,[1,0,0]),[1,1])
    def test_velocity_kf(self):
        k=VelocityKF(.04)
        for i in range(50):v=k.step(np.array([.58+i*.004,0,.42]))
        np.testing.assert_allclose(v,[.1,0,0],atol=.005)
    def test_policy_full_inference_target_is_estimated(self):
        class Model:
            def predict(self,x,deterministic=True):self.x=x.copy();return np.zeros(4,np.float32),None
        class Env:
            table_z=.4;control_dt=.04;hold_lift_steps=5;grasp_local=np.array([0,0,-.12]);data=object();target_xy=np.array([.59,.07])
            def _pose(self):return np.array([.58,0,.54]),np.eye(3)
        e=Env();rig=SimpleNamespace(data=e.data);m=Model();p=Policy(m,e,'full_zero',rig,'blue');d=Detection(np.array([.581,.002,.42]),100,3,0.,'measured')
        with patch('eval_rgbd_sac.Locator') as l:
            l.return_value.locate.return_value=(d,[]);p.predict(obs());a=m.x.copy();np.testing.assert_allclose(p.target,[.581,.062]);e.target_xy=np.array([.9,.9]);p2=Policy(m,e,'full_zero',rig,'blue');x=obs();x[27:38]=123;x[40:42]=1;x[43:46]=1;p2.predict(x);np.testing.assert_array_equal(m.x,a)
    def test_missing_not_hidden_in_metric(self):
        r=dict(policy_step=0,detected=0,true_left=0,true_right=0,true_table=1,true_lift=0,source='lost');q=metrics([r]);self.assertEqual(q['coverage'],0);self.assertIsNone(q['xy_rmse_mm'])
    def test_pair(self):
        q=paired({1:True,2:False},{1:False,2:True});self.assertEqual(q['delta_pp'],0);self.assertEqual(q['gains'],1)

if __name__=='__main__':unittest.main()
