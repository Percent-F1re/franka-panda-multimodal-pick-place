"""V6.1: isolated touch-site MJCF derivation and sensor-only contact decoder.
No changes to original XML, actuator, collision geom, mass, or controllers.
"""
from contextlib import contextmanager
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

NAMES = ('v6_left_touch', 'v6_right_touch')
BODIES = ('left_finger', 'right_finger')


def _vector(text):
    a = np.asarray(text.split(), float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f'Invalid 3-vector: {text}')
    return a


def _fmt(a):
    return ' '.join(f'{x:.9g}' for x in a)


def add_touch_sites(root, margin=0.0015):
    """Derive one box enclosing the five local pad boxes per finger.
    The right finger is already rotated in MJCF; use local coordinates for both.
    This is a spatial sensor, not an object-identity or contact-pair oracle.
    """
    if not 0 < margin <= .005:
        raise ValueError('margin must be in (0, 0.005] m')
    sensor = root.find('sensor')
    if sensor is None:
        sensor = ET.SubElement(root, 'sensor')
    report = []
    for body_name, name in zip(BODIES, NAMES):
        bodies = root.findall(f'.//body[@name="{body_name}"]')
        if len(bodies) != 1 or any(x.get('name') == name for x in root.iter()):
            raise ValueError(f'Unexpected finger body or duplicate sensor: {body_name}')
        body = bodies[0]
        lo, hi = [], []
        for i in range(1, 6):
            cls = f'fingertip_pad_collision_{i}'
            instances = body.findall(f'geom[@class="{cls}"]')
            defaults = root.findall(f'.//default[@class="{cls}"]/geom')
            if len(instances) != 1 or len(defaults) != 1:
                raise ValueError(f'Expected one {cls} geom and default in {body_name}')
            spec = dict(defaults[0].attrib, **instances[0].attrib)
            if spec.get('type') != 'box' or any(k in spec for k in ('quat','euler','axisangle','xyaxes','zaxis','fromto')):
                raise ValueError(f'Unexpected pad orientation/type for {cls}; inspect local XML')
            pos, size = _vector(spec['pos']), _vector(spec['size'])
            if np.any(size <= 0):
                raise ValueError(f'Invalid pad size: {cls}')
            lo.append(pos - size); hi.append(pos + size)
        low, high = np.min(lo, axis=0), np.max(hi, axis=0)
        center, half = (low + high)/2, (high - low)/2 + margin
        site = name + '_site'
        ET.SubElement(body, 'site', name=site, type='box', pos=_fmt(center),
                      size=_fmt(half), rgba='0 0 0 0', group='5')
        ET.SubElement(sensor, 'touch', name=name, site=site)
        report.append(dict(body=body_name, sensor=name, site=site,
                           center_m=center.tolist(), half_size_m=half.tolist()))
    return report


def _write_xml(path, root):
    blob = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    if not path.exists() or path.read_bytes() != blob:
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(blob); tmp.replace(path)


@contextmanager
def tactile_scene(margin=.0015):
    """Redirect the existing dual scene generator within this CLI process only.
    New files live next to source XML to preserve relative mesh/include paths.
    Not thread-safe; intended for one CLI evaluation at a time.
    """
    import envs.dual_scene_core as dual
    keys = ('SOURCE_ROBOT', 'SOURCE_SCENE', 'DUAL_ROBOT', 'DUAL_SCENE')
    original = {k: Path(getattr(dual,k)) for k in keys}
    if any('v6_touch' in p.stem for p in original.values()):
        raise RuntimeError('Nested tactile scene context not supported')
    paths = {k:p.with_name(p.stem+'_v6_touch'+p.suffix) for k,p in original.items()}
    robot = ET.parse(original['SOURCE_ROBOT']).getroot()
    report = add_touch_sites(robot, margin)
    scene = ET.parse(original['SOURCE_SCENE']).getroot()
    includes = scene.findall('include')
    if len(includes) != 1 or includes[0].get('file') != original['SOURCE_ROBOT'].name:
        raise RuntimeError('Local scene include layout differs from public repository')
    includes[0].set('file', paths['SOURCE_ROBOT'].name)
    _write_xml(paths['SOURCE_ROBOT'], robot)
    _write_xml(paths['SOURCE_SCENE'], scene)
    try:
        for k,p in paths.items(): setattr(dual,k,p)
        compiled_scene = dual.ensure_dual_scene()
        yield dict(sites=report, original_files={k:str(v) for k,v in original.items()},
                   derived_files={k:str(v) for k,v in paths.items()}, scene=str(compiled_scene))
    finally:
        for k,p in original.items(): setattr(dual,k,p)


class TouchReader:
    """Reads only the two scalar native MuJoCo touch sensor channels (newtons)."""
    def __init__(self, model):
        import mujoco as mj
        self.model = model
        self.addresses = []
        for name,body in zip(NAMES,BODIES):
            i = mj.mj_name2id(model,mj.mjtObj.mjOBJ_SENSOR,name)
            if i < 0 or int(model.sensor_dim[i]) != 1 or int(model.sensor_type[i]) != int(mj.mjtSensor.mjSENS_TOUCH):
                raise RuntimeError(f'Missing/invalid compiled touch sensor: {name}')
            site = int(model.sensor_objid[i]); bid = mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,body)
            if bid < 0 or int(model.site_bodyid[site]) != bid:
                raise RuntimeError(f'Unexpected sensor body: {name}')
            self.addresses.append(int(model.sensor_adr[i]))

    def read(self, data):
        f = np.asarray(data.sensordata[self.addresses],float).copy()
        if f.shape != (2,) or not np.isfinite(f).all() or np.any(f < -1e-8):
            raise FloatingPointError(f'Invalid touch sensor readings: {f}')
        return np.maximum(f,0.)


class ContactDecoder:
    """Independent hysteresis on each measured normal-force channel.
    Thresholds are provisional, not calibrated hardware parameters.
    """
    def __init__(self, on=.2, off=.1):
        if not np.isfinite([on,off]).all() or not 0 <= off < on:
            raise ValueError('Expected 0 <= off < on')
        self.on, self.off = float(on),float(off)
        self.active = np.zeros(2,dtype=bool)

    def step(self, forces):
        f = np.asarray(forces,float)
        if f.shape != (2,) or not np.isfinite(f).all() or np.any(f<0):
            raise ValueError('Expected two nonnegative force measurements')
        self.active = np.where(self.active, f > self.off, f >= self.on)
        return self.active.astype(np.float32)
