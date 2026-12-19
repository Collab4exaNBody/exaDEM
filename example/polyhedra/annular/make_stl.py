# Generates the STL files of the large annular shear example (binary, local frames).
import math, struct

def write(name, tris):
    with open(name, 'wb') as f:
        f.write(name.encode().ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        for t in tris:
            a, b, c = t
            u = [b[i] - a[i] for i in range(3)]; v = [c[i] - a[i] for i in range(3)]
            n = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
            l = math.sqrt(sum(x*x for x in n)) or 1.0
            f.write(struct.pack('<3f', *[x/l for x in n]))
            for p in t:
                f.write(struct.pack('<3f', *p))
            f.write(struct.pack('<H', 0))

def cylinder(r, z0, z1, n=128):
    tris = []
    for k in range(n):
        a0, a1 = 2*math.pi*k/n, 2*math.pi*(k+1)/n
        p = lambda a, z: (r*math.cos(a), r*math.sin(a), z)
        tris += [(p(a0, z0), p(a1, z0), p(a1, z1)), (p(a0, z0), p(a1, z1), p(a0, z1))]
    return tris

def ribbed_plate(r0, r1, nribs, h, w, n=144):
    tris = []
    p = lambda r, a, z=0.0: (r*math.cos(a), r*math.sin(a), z)
    for k in range(n):
        a0, a1 = 2*math.pi*k/n, 2*math.pi*(k+1)/n
        tris += [(p(r0, a0), p(r1, a1), p(r1, a0)), (p(r0, a0), p(r0, a1), p(r1, a1))]
    # radial triangular ribs under the plate
    for k in range(nribs):
        a = 2*math.pi*k/nribs
        c, s = math.cos(a), math.sin(a)
        q = lambda r, t, z: (r*c - t*s, r*s + t*c, z)
        for (ta, tb) in ((-0.5*w, 0.0), (0.0, 0.5*w)):
            za = 0.0 if ta != 0.0 else -h
            zb = 0.0 if tb != 0.0 else -h
            tris += [(q(r0, ta, za), q(r1, ta, za), q(r1, tb, zb)), (q(r0, ta, za), q(r1, tb, zb), q(r0, tb, zb))]
        for r in (r0, r1):
            tris.append((q(r, -0.5*w, 0.0), q(r, 0.0, -h), q(r, 0.5*w, 0.0)))
    return tris

write('axis_large.stl', cylinder(5.0, -0.5, 30.5))
write('top_plate_ribbed.stl', ribbed_plate(5.1, 15.9, 36, 0.35, 0.6))
print('sector area (1/6 of the plate ring):', math.pi*(15.9**2 - 5.1**2)/6)
