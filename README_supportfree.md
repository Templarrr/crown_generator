# Support-free head accessories

`supportfree_generator.py` is a companion to `crown_generator.py`. It takes the same head
measurements and the same smooth, "molten" style, but every piece is drawn to print in
**PLA with no supports at all**. It writes one watertight STL, already standing in its print
orientation with its flat base on z = 0, and checks the finished mesh before you print it.

| Design | What it is | Print base |
|---|---|---|
| `cathedral` | Closed gothic circlet: a solid band, an arcade of ogee arches holding paired lancets, lozenges and daggers, crocketed pinnacles and finials | Its own band |
| `masque` | Gothic half-mask to match: pointed-arch eyes, a spired top edge with crocket teeth, a lozenge chevron over each eye, an arcade of lancet windows across the cheeks, spired wings, elastic holes at the temples | Its flat lower edge, across the cheeks |
| `phantom` | Asymmetric three-quarter mask over one side of the face, forehead to jaw: organic Voronoi lace in which every cell is a small pointed window | Its flat jaw-line edge |
| `eartip` | Leaf-veined elf ear tip that slips over the top of the ear (mirror it in the slicer for the other ear) | Its open lower rim |
| `antler` | Branching antler that slides onto a plain 10 mm headband (print one mirrored for the other side) | Its pedestal |

Example renders and meshes for the default head are in `supportfree_examples/`.

`cathedral` and `masque` share one design language, but they are not a wearable set as they
stand: the mask's spires rise into the space the circlet's band takes up on the forehead.

## Usage

```bash
python supportfree_generator.py --design masque --out masque.stl --preview masque.png
python supportfree_generator.py --design cathedral --circumference 548 --front-to-back 282 \
    --ear-to-ear 252 --brow-to-band 22 --front-to-ear 120 --band-to-tragus 43 --out my_circlet.stl
python supportfree_generator.py --design antler --help        # that design's own options
```

The head measurements (`--circumference` ... `--band-to-tragus`) are the six from
`crown_generator.py`; see its README and `measurements.png`. `--preview` renders the piece
worn on a head next to how it sits on the build plate. `--check-render` renders the print
orientation from below with every overhang in red.

## How the designs stay printable

FDM can build a surface only on top of what is already there. So every design follows these rules:

- **One flat base.** All of the piece grows up from one plane on the plate, and nothing starts
  in mid-air.
- **Everything climbs.** No strut or edge with material above it is flatter than the design
  limit (`--min-slope`, default 50 degrees above horizontal; the check uses 45). Curves are built
  from arcs and straight runs that never drop below the limit: lancets, ogees, flame points,
  leaf veins.
- **Every opening ends in a point.** A hole's top is always two steep flanks meeting in a
  point, like a gothic window or a teardrop. It is never flat or round. A hole's bottom and a
  piece's top edge face upward and can take any shape, which is why the silhouettes are free.
- **Wall lean is budgeted.** Walls that lean (the dome, a face narrowing toward the jaw, the
  nose ridge, the ear-tip cone) take some slope away from anything drawn on them. Each design
  steepens its patterns to compensate (for example, 64 degree vein roofs on a wall leaning 30
  degrees) and measures thickness along the true surface normal.
- **No traps.** There are no balls on stalks and no down-curling hooks. Strap holes and the
  headband slot are teardrops or have pointed roofs. The plate edge is cut square, because a
  rounded edge would overhang the plate.

Thickness (on top of support-free):

- Nothing is thinner than `--min-feature` (0.8 mm, two 0.4 mm perimeters), and nothing
  load-bearing is thinner than `--min-load` (2 mm). The design adds `--thin-margin` (0.3 mm) for
  smoothing.
- The rounding that blunts sheet tips would erase any web narrower than twice its radius, so the
  masks keep their webs wider than that.

## The checks

Every build prints a report on the final mesh:

- **Overhang:** the down-facing area steeper than `--check-angle` (45 degrees past vertical),
  grouped into patches. In these designs what is left is the tiny crotch at the very top of
  each pointed hole, a few mm2 each, which FDM bridges without trouble.
- **Loose local minima:** spots that would start printing in mid-air. Must be 0.
- **Thickness:** measured exactly by casting a cone of 9 rays inward from up to 60,000 surface
  points and taking the median. Thin points are grouped. A long group is a real thin strut or web
  and fails the check. The free last 3.5 mm of a spike, and lone spots under 1.5 mm across at
  the sharp top corner of a hole, are listed separately.

`printability: PASS` means watertight, no thin regions, no loose minima and no overhang patch
of 10 mm2 or more that is also wider than 3 mm. Width is the span the printer must bridge: the
apex crease of a long pointed slot can add up to a large area while staying 2-3 mm wide. The checker was calibrated on deliberately bad input: the original
`crown_generator.py` crown shows 21% overhanging area and 31 loose minima, and 0.9, 1.6 and 2.1 mm
test posts are all flagged under the 2 mm rule.

## Printing

- PLA, 0.4 mm nozzle, 0.12-0.2 mm layers, 3 walls, and no supports.
- Use a 5-8 mm brim for the tall, thin-based pieces (`phantom` is 166 mm tall on a curved
  jaw edge, `masque` and `cathedral` stand on long thin edges). Print slowly and with full
  cooling on the spires and tips.
- Fit is only as good as the simple head model. Print a fast draft first. The masks and the
  ear tip in particular depend on faces and ears that the model only approximates (`--clearance`,
  `--nose-height`, `--length` and `--depth` of the ear tip).
- Requirements are the same as `crown_generator.py`, plus `numba` for the renderer and the
  thickness check.
