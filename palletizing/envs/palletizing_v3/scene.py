from dataclasses import dataclass

import numpy as np
import sapien
from transforms3d.euler import euler2quat


def aim(eye, target):
    forward = np.asarray(target, dtype=float) - np.asarray(eye)
    forward /= np.linalg.norm(forward)
    up = np.array([0., 0., 1.])
    if abs(forward @ up) > .99:
        up = np.array([0., 1., 0.])
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((forward, left, np.cross(forward, left)))
    matrix[:3, 3] = eye
    return sapien.Pose(matrix)


def material(color):
    return sapien.render.RenderMaterial(base_color=[*color, 1.], roughness=.8)


@dataclass
class Box:
    id: str
    sku: str
    size: np.ndarray
    mass: float
    entity: object
    body: object


@dataclass
class Pallet:
    id: str
    center: np.ndarray
    size: np.ndarray
    entity: object

    @property
    def top(self):
        return self.center[2] + self.size[2] / 2

    def record(self):
        return {'id': self.id, 'center': self.center.tolist(), 'size': self.size.tolist()}


class Workcell:
    def __init__(self, config, render=True):
        self.config, self.render = config, render
        self.scene = sapien.Scene() if render else sapien.Scene([sapien.physx.PhysxCpuSystem()])
        self.scene.set_timestep(1 / config['physics_hz'])
        self.scene.default_physical_material = self.scene.create_physical_material(.7, .6, 0.)
        self.scene.add_ground(0., render=render)
        if render:
            self.scene.set_ambient_light([.6, .6, .65])
            self.scene.add_directional_light([.4, .5, -1.2], [1.2, 1.15, 1.1], shadow=True)
            self.scene.add_directional_light([-1., -.5, -1.], [.45, .5, .6])
        self.boxes, self.pallets, self.solids, self.solid_records, self.visual_records = {}, {}, {}, {}, {}
        self.conveyor = Conveyor(self)

    def solid(self, name, center, size, color, collision=True):
        builder = self.scene.create_actor_builder()
        builder.set_initial_pose(sapien.Pose(center))
        if collision:
            builder.add_box_collision(half_size=np.asarray(size) / 2,
                                      material=self.scene.default_physical_material)
        if self.render:
            builder.add_box_visual(half_size=np.asarray(size) / 2, material=material(color))
        entity = builder.build_static(name=name)
        body = entity.find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
        if body:
            for shape in body.collision_shapes:
                shape.set_contact_offset(.00015)
        self.solids[name] = entity
        self.visual_records[name] = {'size': list(size), 'color': list(color)}
        if collision:
            self.solid_records[name] = (np.asarray(center), np.asarray(size))
        return entity

    def add_pallet(self, name, center):
        size = np.asarray(self.config['pallet_mm']) * self.config['scale'] / 1000
        center = np.asarray(center, dtype=float).copy()
        center[2] += size[2] / 2
        entity = self.solid(name, center, size, [.66, .44, .25])
        if self.render:
            # Dark deck rim keeps adjacent pallets readable as separate units.
            rim = [.42, .28, .16]
            top = center[2] + size[2] / 2 + .001
            for sign in (-1, 1):
                self.solid(f'{name}_rim_x{sign}', [center[0] + sign * (size[0] / 2 - .006), center[1], top],
                           [.012, size[1], .002], rim, collision=False)
                self.solid(f'{name}_rim_y{sign}', [center[0], center[1] + sign * (size[1] / 2 - .006), top],
                           [size[0], .012, .002], rim, collision=False)
        pallet = Pallet(name, center, size, entity)
        self.pallets[name] = pallet
        return pallet

    def add_box(self, id_, sku, center, yaw=0.):
        carton = self.config['cartons'][sku]
        size = np.asarray(carton['size_mm']) * self.config['scale'] / 1000
        mass = carton['mass_kg']
        builder = self.scene.create_actor_builder()
        builder.set_initial_pose(sapien.Pose(center, euler2quat(0, 0, yaw)))
        builder.add_box_collision(half_size=size / 2, material=self.scene.default_physical_material)
        if self.render:
            builder.add_box_visual(half_size=size / 2, material=material(carton['color']))
            builder.add_box_visual(pose=sapien.Pose([0, 0, size[2] / 2 + .0001]),
                                   half_size=[size[0] / 2, .003, .0001], material=material([.72, .62, .45]))
        square = size * size
        builder.set_mass_and_inertia(mass, sapien.Pose(), mass * (square.sum() - square) / 12)
        entity = builder.build(name=id_)
        body = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        body.solver_position_iterations = 32
        body.solver_velocity_iterations = 10
        body.sleep_threshold = 1e-7
        for shape in body.collision_shapes:
            shape.set_contact_offset(.00015)
            shape.set_rest_offset(0.)
        box = Box(id_, sku, size, mass, entity, body)
        self.boxes[id_] = box
        return box

    def contacts(self):
        return {frozenset(b.entity.name for b in contact.bodies)
                for contact in self.scene.get_contacts()
                if any(abs(p.normal[2]) > .7 and p.separation <= .001 for p in contact.points)}

    def samples(self, ids=None):
        records = []
        for id_ in self.boxes if ids is None else ids:
            box = self.boxes[id_]
            pose = box.entity.pose
            matrix = pose.to_transformation_matrix()
            records.append({'id': id_, 'sku': box.sku, 'center': pose.p.tolist(), 'size': box.size.tolist(),
                            'yaw': float(np.arctan2(matrix[1, 0], matrix[0, 0])),
                            'tilt': float(np.arccos(np.clip(matrix[2, 2], -1, 1))),
                            'linear_velocity': box.body.linear_velocity.tolist(),
                            'angular_velocity': box.body.angular_velocity.tolist()})
        return records


class Conveyor:
    def __init__(self, workcell):
        self.workcell = workcell
        spec = workcell.config['scene']
        self.center = np.asarray(spec['conveyor_center'], dtype=float)
        self.top = spec['conveyor_top']
        self.length, self.width = spec['conveyor_length'], spec['conveyor_width']
        self.speed = .15
        self.mode, self.capture_id = 'stopped', None
        self.previous, self.crossed, self.signed = {}, set(), set()
        center = [self.center[0], self.center[1], self.top - .015]
        workcell.solid('conveyor_belt', center, [self.length, self.width, .03], [.15, .18, .21])
        for sign in (-1, 1):
            workcell.solid(f'conveyor_rail_{sign}', [center[0], center[1] + sign * (self.width / 2 + .01), self.top],
                          [self.length, .012, .035], [.15, .4, .57])
        self.exit_x = self.center[0] - self.length * .36
        self.entry_x = self.center[0] + self.length * .33
        workcell.solid('outlet_marker', [self.center[0], self.center[1], self.top + .0001],
                      [.025, self.width * .9, .0002], [.65, .65, .65], collision=False)

    def pickup(self, size):
        return np.array([self.center[0], self.center[1], self.top + size[2] / 2])

    def entry(self, size):
        point = self.pickup(size)
        point[0] = self.entry_x
        return point

    def supported(self):
        points = {}
        for contact in self.workcell.scene.get_contacts():
            names = [b.entity.name for b in contact.bodies]
            if 'conveyor_belt' not in names:
                continue
            id_ = names[1 - names.index('conveyor_belt')]
            if id_ not in self.workcell.boxes:
                continue
            for point in contact.points:
                if abs(point.normal[2]) > .7 and point.separation <= .001:
                    points.setdefault(id_, []).append(point.position)
        return points

    def step(self, held=None):
        support = self.supported()
        self.crossed.clear()
        for id_, points in support.items():
            box = self.workcell.boxes[id_]
            if box is held or id_ in self.signed:
                continue
            x = float(box.entity.pose.p[0])
            velocity = float(box.body.linear_velocity[0])
            target = -self.speed if self.mode != 'stopped' else 0.
            if self.mode == 'feed' and self.capture_id == id_:
                target = float(np.clip(5 * (self.center[0] - x), -self.speed, self.speed))
            if self.mode == 'ship' and id_ in self.previous and self.previous[id_] > self.exit_x >= x and velocity < -.02:
                self.signed.add(id_)
                self.crossed.add(id_)
            self.previous[id_] = x
            if self.mode == 'feed' and abs(x - self.center[0]) < .0006:
                target = 0.
            friction = np.sign(target) * .75 * 9.81 if abs(target) > 1e-5 else 0.
            force = np.array([box.mass * (np.clip(65 * (target - velocity), -6., 6.) + friction), 0., 0.], dtype=np.float32)
            box.body.add_force_at_point(force, np.mean(points, axis=0).astype(np.float32))

    def ready(self, id_):
        box = self.workcell.boxes[id_]
        return (id_ in self.supported() and abs(box.entity.pose.p[0] - self.center[0]) < .0015
                and np.linalg.norm(box.body.linear_velocity) < .01)
