"""V6.2: world-fixed instrumented work surface; no collision changes."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from tactile_sensor import add_touch_sites, _write_xml, _vector, _fmt

TABLE_SENSOR = 'v62_table_touch'

def add_table_site(root, half_depth=.003):
    if not 0 < half_depth <= .01: raise ValueError('Invalid sensing depth')
    world=root.find('worldbody')
    if world is None: raise ValueError('Missing worldbody')
    geoms=world.findall("geom[@name='table_top']")
    if len(geoms)!=1: raise ValueError('Expected one world-fixed table_top')
    g=geoms[0]
    if g.get('type')!='box' or any(k in g.attrib for k in ('quat','euler','axisangle','xyaxes','zaxis','fromto')):
        raise ValueError('Expected axis-aligned table_top box')
    p,s=_vector(g.get('pos')),_vector(g.get('size'))
    if np.any(s<=0): raise ValueError('Invalid table size')
    if any(e.get('name') in (TABLE_SENSOR,TABLE_SENSOR+'_site') for e in root.iter()): raise ValueError('Duplicate table sensor')
    center=p+np.array([0,0,s[2]])
    half=np.array([s[0],s[1],half_depth])
    ET.SubElement(world,'site',name=TABLE_SENSOR+'_site',type='box',pos=_fmt(center),size=_fmt(half),rgba='0 0 0 0',group='5')
    sensor=root.find('sensor')
    if sensor is None: sensor=ET.SubElement(root,'sensor')
    ET.SubElement(sensor,'touch',name=TABLE_SENSOR,site=TABLE_SENSOR+'_site')
    return dict(sensor=TABLE_SENSOR,center_m=center.tolist(),half_size_m=half.tolist(),table_z_m=float(center[2]))

def derive_scene(margin=.0015,half_depth=.003):
    # Explicit scene override; no monkeypatch and no overwrite of V6.1.
    from envs.dual_scene_core import ensure_dual_scene
    base=Path(ensure_dual_scene()); scene=ET.parse(base).getroot()
    includes=scene.findall('include')
    if len(includes)!=1: raise ValueError('Unexpected scene includes')
    robot=base.parent/includes[0].get('file'); rr=ET.parse(robot).getroot()
    fingers=add_touch_sites(rr,margin); table=add_table_site(scene,half_depth)
    rp=robot.with_name(robot.stem+'_v62'+robot.suffix); sp=base.with_name(base.stem+'_v62'+base.suffix)
    includes[0].set('file',rp.name)
    _write_xml(rp,rr); _write_xml(sp,scene)
    return sp,dict(fingers=fingers,table=table,base_scene=str(base),base_robot=str(robot),scene=str(sp),robot=str(rp))

class TableReader:
    def __init__(self,model):
        import mujoco as mj
        i=mj.mj_name2id(model,mj.mjtObj.mjOBJ_SENSOR,TABLE_SENSOR)
        if i<0 or int(model.sensor_dim[i])!=1 or int(model.sensor_type[i])!=int(mj.mjtSensor.mjSENS_TOUCH): raise RuntimeError('Missing table touch sensor')
        if int(model.site_bodyid[int(model.sensor_objid[i])])!=0: raise RuntimeError('Table sensing site must be world-fixed')
        self.address=int(model.sensor_adr[i])
    def read(self,data):
        f=float(data.sensordata[self.address])
        if not np.isfinite(f) or f < -1e-8: raise FloatingPointError('Invalid table force')
        return max(0.,f)

class SupportDecoder:
    def __init__(self,on=.1,off=.05):
        if not np.isfinite([on,off]).all() or not 0<=off<on: raise ValueError('Expected 0 <= off < on')
        self.on=on; self.off=off; self.active=False
    def step(self,f):
        if not np.isfinite(f) or f<0: raise ValueError('Invalid table force')
        self.active=bool(f>self.off if self.active else f>=self.on)
        return self.active
