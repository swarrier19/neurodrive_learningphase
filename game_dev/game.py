from ursina import *
from ursina.prefabs.health_bar import HealthBar
import random

app = Ursina()
Sky()
Entity(model='plane', scale=100, texture='white_cube', texture_scale=(50, 50), color=color.gray)
car = Entity(model='cube', color=color.red, scale=(1.5, 0.8, 3), y=0.5, collider='box')

for x, z, sx, sz in [(0, 50, 100, 1), (0, -50, 100, 1), (50, 0, 1, 100), (-50, 0, 1, 100)]:
    Entity(model='cube', color=color.azure, position=(x, 1, z), scale=(sx, 2, sz), collider='box')

rng = random.Random(1)
for _ in range(30):
    x, z = rng.uniform(-45, 45), rng.uniform(-45, 45)
    if abs(x) > 5 or abs(z) > 5:
        Entity(model='cube', color=color.orange, position=(x, 1, z), scale=2, collider='box')

health = HealthBar(max_value=100)
timer_text = Text(position=(-0.85, 0.4), scale=2)
speed, elapsed, cooldown = 0, 0, 0

def update():
    global speed, elapsed, cooldown
    if health.value > 0:
        elapsed += time.dt
        cooldown -= time.dt
        speed += (held_keys['w'] - held_keys['s']) * 20 * time.dt
        speed = clamp(speed * (1 - 0.8 * time.dt), -8, 20)
        old_pos, old_rot = car.position, car.rotation_y
        car.rotation_y += (held_keys['d'] - held_keys['a']) * speed * 6 * time.dt
        car.position += car.forward * speed * time.dt
        if car.intersects().hit:
            car.position, car.rotation_y = old_pos, old_rot
            if cooldown <= 0 and abs(speed) > 2:
                health.value -= 10
                cooldown = 0.5
            speed = -speed * 0.3
    state = '' if health.value > 0 else '  WRECKED - press R'
    timer_text.text = f'Time: {elapsed:.1f}{state}'
    target = car.position - car.forward * 12 + Vec3(0, 6, 0)
    camera.position = lerp(camera.position, target, min(1, 4 * time.dt))
    camera.look_at(car)
    sync()
    update_map()

def input(key):
    global speed, elapsed
    if key == 'r':
        car.position, car.rotation_y = Vec3(0, 0.5, 0), 0
        health.value, speed, elapsed = 100, 0, 0
from net import Net
net, remotes, net_timer = Net(), {}, 0
net_text = Text(position=(-0.85, 0.35))

def sync():
    global net_timer
    net_timer += time.dt
    if net_timer >= 0.05:
        net_timer = 0
        net.send({"type": "state", "x": car.x, "z": car.z, "rot": car.rotation_y, "speed": speed})
    while not net.inbox.empty():
        m = net.inbox.get()
        if m["type"] == "left":
            if m["id"] in remotes:
                destroy(remotes.pop(m["id"]))
                net_text.text = "Other player left"
            continue
        if m["id"] not in remotes:
            remotes[m["id"]] = Entity(model='cube', color=color.blue, scale=(1.5, 0.8, 3))
        other = remotes[m["id"]]
        other.position, other.rotation_y = Vec3(m["x"], 0.5, m["z"]), m["rot"]
        net_text.text = f"Other speed: {m['speed']:.1f}"

minimap = Entity(parent=camera.ui, model='quad', color=color.black66, scale=0.25, position=(0.7, -0.32))

def dot(c, x=0, z=0):
    return Entity(parent=minimap, model='quad', color=c, scale=0.04, position=(x/100, z/100, -0.1))

for e in list(scene.entities):
    if e.color == color.orange:
        dot(color.orange, e.x, e.z)
me, others = dot(color.red), {}

def update_map():
    me.position = (car.x/100, car.z/100, -0.2)
    for cid in list(others):
        if cid not in remotes:
            destroy(others.pop(cid))
    for cid, other in remotes.items():
        if cid not in others:
            others[cid] = dot(color.blue)
        others[cid].position = (other.x/100, other.z/100, -0.2)
app.run()