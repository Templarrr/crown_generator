# Organic lattice crown generator

**English** | [Українська](README_UA.md)

`crown_generator.py` builds a made-to-measure, 3D-printable headpiece in the style of the
"molten silver" crowns: an open-back tiara made of an organic Voronoi lattice, with

- a V-point dropping onto the forehead,
- a side panel on each side: one lattice running from a rounded tip on the cheekbone, around
  the ear (the ear sits in one large cell) and behind it. It has no sharp points, for comfort
  and easy printing, and a soft fillet where it joins the band,
- 7 evenly spaced horns. Every horn is steered toward one shared end direction: back and
  slightly up. It stays on the head only while that direction would cut into the head. So the
  front horns hug the forehead and crown, the side horns leave the head almost at once and
  spread out at the back, and all the horn ends run close to parallel. Toward the sides the
  horns get a little shorter,
- a **flat print base**: the bottom edge of both side panels is cut on one horizontal plane,
  giving a solid strip at least 3 mm wide that sits flat on the build plate,
- optional small loops at the back ends for an elastic cord.

You give it seven head measurements, and it writes a single watertight STL in millimetres.

## Files

| File | What it is |
|---|---|
| `crown_generator.py` | The generator |
| `measurements.png` | How to take the 7 measurements; the default crown is drawn on the head |
| `crown_default.stl` | Sample crown for an average adult head (the script defaults) |
| `crown_default_preview.png` | That sample on a plain head model: front, three-quarter, side and back views |
| `requirements.txt` | Python packages |

## Setup

```bash
pip install -r requirements.txt      # numpy scipy trimesh scikit-image fast-simplification matplotlib
```
Python 3.10 or newer.

## 1. Measure the head

![measurements](measurements.png)

Take all measurements in **millimetres**. A soft tailor's tape is the easiest tool. Measure
over the hair as it will be styled when the crown is worn.

| # | Option | Default | How |
|---|---|---|---|
| 1 | `--circumference` | 565 | Tape along the *band line*: mid-forehead, just above the ears, widest point at the back |
| 2 | `--length` | 190 | Straight line from between the eyebrows to the farthest point at the back (two books and a ruler) |
| 3 | `--width` | 152 | Straight line across the widest part, just above the ears |
| 4 | `--brow-to-band` | 25 | From the top of the eyebrows up to where the band should sit |
| 5 | `--band-to-vertex` | 85 | From the band line up to the top of the head (lay a book flat on the head and measure down) |
| 6 | `--front-to-ear` | 125 | Tape along the band line from the forehead centre to where the ear meets the head at the front |
| 7 | `--band-to-tragus` | 45 | From the band line straight down to the tragus (the nub in front of the ear canal) |

The script takes the circumference (1) as exact. Length (2) and width (3) only set how oval
the band is. Measurements 4, 6 and 7 place the forehead point, the cheek tip, the ear cell
and the flat base below the ear.

## 2. Generate

```bash
python crown_generator.py \
    --circumference 548 --length 186 --width 148 --brow-to-band 22 \
    --band-to-vertex 82 --front-to-ear 120 --band-to-tragus 43 \
    --out my_crown.stl --preview my_crown.png
```

A build takes about 20 seconds. The script prints the size, the volume, the approximate PLA
weight and a watertightness check. Use `--preview` to see the result on a head before
printing. To make only the measurement guide, run
`python crown_generator.py --no-stl --diagram measurements.png`.

### Style options

| Option | Default | Effect |
|---|---|---|
| `--front-height` / `--side-height` | 78 / 38 | Lattice height above the band at the front and at the temples |
| `--back-extent` | 70 | How far the band reaches past the front of the ear |
| `--cell` | 19 | Lattice cell size (bigger = fewer, larger holes) |
| `--strut` / `--rim` / `--band` | 1.25 / 1.9 / 2.3 | Radius of the inner struts, the outline and the bottom band |
| `--horns` | 7 | Number of horns, evenly spaced (odd = one at the front centre) |
| `--horn-length` | 130 | Front horn length |
| `--horn-taper` | 0.3 | How much shorter the rearmost horns are than the front one (0.3 = 30%) |
| `--horn-angle` | 20 | Shared end direction of the horns, in degrees above horizontal (pointing back) |
| `--horn-spread` | 0.10 | Sideways fan-out of the horn ends; 0 = exactly parallel (default: within about 11°) |
| `--spike-scale` | 1.0 | Multiplier on all horn lengths; 0 = no horns |
| `--cheek-reach` | 0.45 | Where the cheek tip ends; smaller = further forward toward the nose |
| `--cheek-round` | 7 | Corner radius of the rounded cheek tip, mm |
| `--joint-round` | 14 | Size of the fillet where the side panels join the band, mm |
| `--base-drop` | 36 | How far below the tragus the flat base sits; it must stay below the ear lobe |
| `--base-width` | 4.0 | Target width of the flat base strip (keep it at 3 or more) |
| `--elastic-loops` | true | Cord loops at the two back ends |
| `--clearance` | 1.0 | Gap between the head and the inside of the crown; raise it for thick hair |
| `--blend` | 0.9 | Junction smoothness; lower = more webbed, molten look |
| `--seed` | 7 | Different random lattice with the same shape |
| `--voxel` | 0.45 | Mesh resolution; smaller = finer but slower |
| `--target-faces` | 600000 | Decimation target; 0 keeps the full mesh |

## 3. Expected result

![preview](crown_default_preview.png)

With the defaults you get one connected, watertight solid (`crown_default.stl`):

- size about 221 × 172 × 200 mm,
- volume about 61 cm³ (about 76 g in PLA),
- 600k triangles.

Struts are 2.5–4.6 mm thick. The horn roots are about 6.7 mm thick, and the horns taper
to about 1.2 mm tips. The inside follows a simplified head shape: an elliptical band, an
ellipsoid dome above it, and a face that narrows below it.

The STL is positioned **ready to print**: worn orientation (Z up, face toward +X), with the
flat base on **Z = 0**. Each side's base strip is about 72 mm long and 4.3–4.8 mm wide (about
345 mm² per side). Nothing else touches the plate. The script prints the contact area after
each build.

The head shape is an approximation, so check the fit before printing the final piece, for
example with a fast, low-quality draft.

## 3D printing recommendations

- **Process.**
  - Resin (SLA/MSLA) gives the smooth "molten metal" look. Use a tough or ABS-like resin;
    standard resin is brittle in thin horns.
  - FDM works well in **PETG** or **PLA+**. PETG flexes more, which helps when putting it on
    past the ears.
- **Build volume.** The default crown is roughly 22 × 17 × 20 cm.
  - It fits most 256 mm FDM printers.
  - On resin it needs a large-format printer. Otherwise, cut it into front and side parts in
    the slicer or in Meshmixer and glue them back together.
- **Orientation and supports.** Print it upright, as exported, standing on its two flat base
  strips. They need no supports and give a solid first layer; a brim of 5–8 mm on them helps
  on FDM. The lattice above and the horns still need **tree / organic supports**. Grow them
  from the plate, not from the lattice, so they are easy to remove.
  - Resin: either print straight on the flat base on the plate, or tilt it 15–30° on light
    supports if your printer needs that.
  - FDM: 0.4 mm nozzle, 0.12–0.16 mm layers, 3+ walls (the struts are effectively solid),
    and slow outer walls for smooth curves.
- **Fragile parts.** The horn tips are the weakest part.
  - Shorten the horns with `--spike-scale 0.7`.
  - Thicken the whole lattice by +0.2 on `--strut`, `--rim` and `--band`.
  - For children or for costumes that get handled a lot, use `--spike-scale 0`.
- **Finish.** For the silver look, prime, wet-sand lightly, then use a mirror-chrome spray paint.
  Or electroplate a resin print after conductive paint.
- **Wearing.** The back is open, so the crown grips the head. The cord loops take a thin
  elastic or a ribbon around the back. Bobby pins through the lattice also work.
