# World Generator

World Generator is a rule-driven three-dimensional world generator written in
Python. A world is a grid of cells; every cell carries several integers, each
describing one aspect of the cell:

| channel | meaning |
| --- | --- |
| `depth` | the *depth type* (stratum) of the cell: air, the visible surface, lower surface, underground layers, cavern layers, deep rock, or a material defined for structures |
| `cave` | `1` if the cell is a void (hollowed out, a liquid pocket or a carved structure cell), `0` if it is solid rock |
| `liquid` | the liquid filling the cell, if any: sea water, a lava pool on a cavern floor, magma flooding the bottom of the world, an oil field encased in rock (`0` = none) |
| `ore` | the ore that spawned in the (solid) cell, if any (`0` = none) |
| `structure` | the structure that placed the cell, if any (`0` = natural) |

What the strata, liquids, ores and structures are, where they occur and how
the surface is shaped is not hard-coded: it is read from a JSON **rule set**.
Six rule sets and five structures ship with the program. Rule sets can be
written by hand or with the **rule-set editor**; structures can be designed
cell by cell in the **3-D viewer**. Helper scripts find seeds that show every
feature of a rule set and measure how large a world fits in a time budget.

```
$ python -m world_generator --rules overworld --seed 1 -x 64 -y 48 -z 24 --legend
Generated 64x48x24 world with rules 'overworld' (seed=1); surface y 30-47, caves 10122, liquids: water=437, lava=575, oil=679; ores: coal=1864, iron=1636, gold=234, diamond=49; structures (cells): hut=490, well=36, buried_vault=200
--- side view z=12 (composite); x -> across, y down ---
y= 47 |                                                           ^^^  |
        ...
y= 41 |^^                  BBBBBBB^^::::::::::::::::::####co###c######:|
y= 40 |::^^                ^^^^^::::::::::::::::::::#######cc#o########|
y= 39 |::::^^    ^    ^^  ^:::::::::::#####::::::::#######o#coo########|
y= 38 |::::::^^^^:^^^^::^^::::::::::########################co#####c###|
y= 37 |##:::::::::::::::::::::::###########################cc##i##cc###|
y= 36 |##o#::::::::::::::::###########cc#########BBBBB##############...|
        ...
y= 22 |%%%%%%%%%%c%%%%%%%%%%cc%%%.....%%%%%c%%..............%%%%%%@@@%%|
y= 21 |%%%%%%%%%%%%%%%%%%%%%c%%cc......%%c%%cc............L@@@@@@@@@@%%|
        ...
y=  1 |@@@@@@@@@@gg@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@...@@@@@@LLLL|
y=  0 |@@@@@@@@@@@@@@iii@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@...@@@@@LLLLL|
legend:
  ' '  air
  '.'  cave (empty void)
  '^'  surface (depth 0-0)
  ':'  lower_surface (depth 1-3)
  '#'  underground (depth 4-12, caves 8%)
  '%'  caverns (depth 13-24, caves 35%)
  '@'  deep (depth 25+, caves 8%)
  'p'  planks (structures only)
  'B'  stone_bricks (structures only)
  '~'  water (sea up to y=36)
  'L'  lava (pools in deep)
  'o'  oil (pockets in underground)
  'c'  coal ore (in underground, caverns)
  'i'  iron ore (in underground, caverns, deep)
  'g'  gold ore (in caverns, deep)
  'd'  diamond ore (in deep)
  'h'  structure hut (surface; structure view only)
  'W'  structure well (surface; structure view only)
  'V'  structure buried_vault (underground; structure view only)
```

## Contents

- [Status: what it can and cannot do](#status-what-it-can-and-cannot-do)
- [Requirements](#requirements)
- [Command-line usage](#command-line-usage)
- [Rule files](#rule-files)
- [Structures](#structures)
- [Built-in rule sets](#built-in-rule-sets)
- [Scripts: interesting seeds and size budgets](#scripts-interesting-seeds-and-size-budgets)
- [3-D viewer](#3-d-viewer)
- [Editing worlds in the viewer](#editing-worlds-in-the-viewer)
- [Designing structures in the viewer](#designing-structures-in-the-viewer)
- [Rule-set editor](#rule-set-editor)
- [How generation works](#how-generation-works)
- [Views and characters](#views-and-characters)
- [Library usage](#library-usage)
- [World files](#world-files)
- [Performance](#performance)
- [The legacy growth model](#the-legacy-growth-model)
- [Project layout and tests](#project-layout-and-tests)
- [Changes](#changes)
- [Ideas for future work](#ideas-for-future-work)
- [License](#license)

## Status: what it can and cannot do

### Capabilities

* Generate a three-dimensional world of any size (`x`, `z` ≥ 1, `y` ≥ 2)
  with five integer values per cell (depth type, void flag, liquid, ore,
  structure) from a rule set, reproducibly from a seed.
* Shape the surface with seeded fractal value noise or keep it flat, with a
  configurable mean height, amplitude, feature size and roughness.
* Assign depth types by depth below the surface in contiguous bands, for
  example surface / lower surface / underground / caverns / deep.
* Hollow out caverns inside any band at a given density, using one 3-D
  noise field shared by all bands so that cave systems are continuous.
* Place liquids as a sea (air up to a level), a flood (voids up to a
  level), pools on cavern floors, or pockets encased in rock.
* Spawn ores in chosen depth types and depth ranges with a per-cell chance
  and random-walk veins.
* Place structures — predefined groups of cells stored in JSON files — on
  the surface (with ground levelling), inside rock or on cave floors, with
  counts, densities, spacing, slope limits and random rotation. Materials
  can be reserved for structures only.
* Validate custom rule sets and structure files with precise error messages.
* Render text views (side and front slices of every channel, a heightmap
  and a surface view) and print statistics; save and load self-describing
  world files.
* Find a seed whose world shows every feature a rule set allows, or prove
  that none exists at that size; measure the largest cube a rule set can
  generate within a time budget.
* View worlds in a 3-D viewer (OpenGL with multi-core meshing; a Tk
  fallback) with orbit and fly cameras, channel views, horizontal cuts,
  statistics, screenshots, a world generator form and file management.
* Edit worlds cell by cell in the viewer, design structures the same way,
  and create or edit rule sets in a form-based editor with live validation,
  a text preview and a direct link to the viewer.
* Use everything as a library (`World`, `load_rules`, `parse_rules`,
  `Structure`, flat channel arrays).
* Run the original growth model through the `legacy` command.

### Limitations

* No biomes, climate, vegetation, rivers or settlements: the model covers
  geology (surface, strata, caves, liquids, ores) and placed structures.
* The surface is a heightmap: one surface cell per column, no overhangs or
  floating terrain except those built by structures; caves and pockets are
  the only natural voids.
* Nothing is simulated: liquids do not flow, caves do not necessarily reach
  the surface, nothing erodes.
* Rules do not express interactions between features (ore near lava, oil
  near coal). Each rule is independent; a cell holds at most one liquid and
  one ore, and earlier rules win.
* The surface noise is fractal *value* noise, which is blobbier than Perlin
  noise and can show faint lattice alignment at low octave counts.
* A rule file cannot add pipeline stages or channels; the six-stage pipeline
  is fixed.
* Feature presence is random. `find_seed.py` proves impossibility
  statically; otherwise it searches seeds.
* The viewer shows no textures, transparency or lighting beyond fixed face
  shades. The Tk fallback viewer is slow for large worlds, particularly on
  Windows.
* Editing is cell-based: brush sizes 1–3, no selection, copy or fill tools;
  legacy growth-model worlds cannot be edited. Edits do not rerun
  generation.
* The package is not published on PyPI; `pip install -e .` installs it from
  the repository.
* Generation is pure Python: roughly 2–8 s for two million cells depending
  on the rule set (see [Performance](#performance)).
* Channel values are 16-bit (−32768 … 32767); ids above 32767 are rejected.
* World and rule files written by version 2.0 cannot be loaded.

## Requirements

Python 3.9 or newer. The generator, the command line, the scripts, the
rule-set editor and the Tk fallback viewer use the standard library only.
The OpenGL viewer requires `pyglet` and `numpy`
(`pip install -r requirements-viewer.txt`) and an OpenGL 3.3 capable
display; without them it falls back to the Tk viewer. Optionally,
`pip install -e .` installs the package with a `world-generator` command
(`pip install -e ".[viewer]"` also installs the viewer requirements).

## Command-line usage

Run from the repository root:

```
python -m world_generator <command> [options]
python World_Generator.py <command> [options]     # equivalent legacy entry point
```

Commands: `generate` (default), `view`, `rules`, `legacy`. If the first
argument is not a command, `generate` is assumed, so
`python -m world_generator --seed 5` is valid.

### `generate`

```
python -m world_generator generate [--rules NAME|FILE] [-x N] [-y N] [-z N] [--seed S]
                                   [--save FILE] [view options]
```

| Option | Meaning |
| --- | --- |
| `--rules NAME\|FILE` | Built-in rule set name (see `rules list`) or path to a rule file. Default `overworld`. |
| `-x N`, `-y N`, `-z N` | Override the rule set's dimensions. `y` must exceed the rule set's `base_height`. |
| `--seed S` | Seed for reproducible output. A random seed is chosen and printed if omitted. |
| `--save FILE` | Write the world to `FILE` as JSON. |

### `view`

```
python -m world_generator view FILE [view options]
```

Loads a world saved with `--save` and renders it.

### View options (for `generate` and `view`)

| Option | Meaning |
| --- | --- |
| `--view side\|front\|top\|surface` | `side`: vertical slice at fixed `z` (x across, y down). `front`: at fixed `x` (z across). `top`: heightmap as digits 0–9. `surface`: topmost cell of each column that is not empty air. Default `side`. |
| `--slice N` | Slice index for `side`/`front` (default: the middle). |
| `--all` | Render every slice (side/front). |
| `--channel composite\|depth\|cave\|liquid\|ore\|structure` | Which per-cell value to draw (side/front). Default `composite`. |
| `--legend` | Print the character legend. |
| `--stats` | Print statistics: surface heights, cells per depth type, voids, liquids, ores, structures. |
| `--quiet` | Do not render (useful with `--save` or `--stats`). |

### `rules`

```
python -m world_generator rules list              # built-in rule sets with sizes and descriptions
python -m world_generator rules list --time 64    # the same, ordered by the time to generate a 64^3 world
python -m world_generator rules show NAME|FILE    # print a rule set as JSON
python -m world_generator rules validate NAME|FILE
```

### `legacy`

The original growth-model generator; see
[The legacy growth model](#the-legacy-growth-model).

Exit codes: `0` success, `1` runtime error (invalid rule file, unreadable
world file), `2` invalid arguments.

### Examples

```
# The default world, with statistics and legend
python -m world_generator --seed 42 --stats --legend

# A side slice drawing only the liquid channel
python -m world_generator --rules hollow --seed 7 --channel liquid --legend

# Where the structures are: the structure channel of one slice
python -m world_generator --rules overworld --seed 4 --channel structure --slice 20

# A mountain range seen from above, then a front slice showing only ores
python -m world_generator --rules mountains --seed 7 --view top
python -m world_generator --rules mountains --seed 7 --view front --slice 20 --channel ore

# Custom rules, larger than the file states, saved for later
python -m world_generator --rules my_rules.json -x 128 -z 128 --seed 1 --save big.json --quiet
python -m world_generator view big.json --view side --slice 64 --legend

# Start a new rule file from a built-in one
python -m world_generator rules show overworld > my_rules.json
python -m world_generator rules validate my_rules.json
```

## Rule files

A rule set is a single JSON object. `rules show overworld` prints a complete
example and the rule-set editor produces valid files. Keys not marked
*optional* are required; unknown keys are ignored. Every `char` in a rule
set must be unique (and neither the space nor the cave character) so that
text renderings are unambiguous. Depth types, liquids, ores and structures
may carry an optional `"color": "#rrggbb"` for the 3-D viewer.

```jsonc
{
  "format": "world-generator-rules/2",        // exactly this string
  "name": "overworld",                        // shown in output and stored in saved worlds
  "description": "...",                       // optional

  "dimensions": {"x": 64, "y": 64, "z": 48},  // default size; x,z >= 1, y >= 2

  "terrain": {
    "generator": "noise",                     // optional: "noise" (default) or "flat"
    "base_height": 40,                        // mean surface y; 0 <= base_height < dimensions.y
    "amplitude": 10,                          // noise: surface spans base_height +/- amplitude (flat: 0)
    "scale": 20,                              // optional (16): size of the largest features, in cells
    "octaves": 4,                             // optional (4), 1..16: levels of detail
    "persistence": 0.5,                       // optional (0.5), (0,1]: contribution of each finer octave
    "lacunarity": 2.0                         // optional (2.0), >= 1: frequency ratio between octaves
  },

  "caves": {                                  // optional; the 3-D noise used for all cavern bands
    "scale": 7, "octaves": 2, "persistence": 0.5, "lacunarity": 2.0,
    "char": "."                               // optional ("."): character for empty void cells
  },

  "depth_types": [                            // strata, ordered from the surface downwards
    {"name": "surface",       "char": "^", "depth": [0, 0]},
    {"name": "lower_surface", "char": ":", "depth": [1, 3]},
    {"name": "underground",   "char": "#", "depth": [4, 12],   "cave_density": 0.08},
    {"name": "caverns",       "char": "%", "depth": [13, 24],  "cave_density": 0.35},
    {"name": "deep",          "char": "@", "depth": [25, null], "cave_density": 0.08},
    {"name": "planks",        "char": "p", "structure_only": true}      // exists for structures only
  ],

  "liquids": [                                // optional, applied in order
    {"name": "water", "char": "~", "placement": "sea",     "level": 36},
    {"name": "lava",  "char": "L", "placement": "pools",   "depth_types": ["deep"],
     "chance": 0.03, "size": 40, "height": 2},
    {"name": "oil",   "char": "o", "placement": "pockets", "depth_types": ["underground"],
     "chance": 0.002, "size": 30},
    {"name": "magma", "char": "M", "placement": "flood",   "level": 3},
    {"name": "slime", "char": "s", "placement": "none"}                 // structures only
  ],

  "ores": [                                   // optional
    {"name": "coal",    "char": "c", "depth_types": ["underground", "caverns"],
     "chance": 0.02, "vein_size": 4},
    {"name": "diamond", "char": "d", "depth_types": ["deep"],
     "chance": 0.002, "vein_size": 1, "depth": [28, null]},
    {"name": "gem",     "char": "j", "structure_only": true}            // structures only
  ],

  "structures": [                             // optional, see "Structures"
    {"name": "hut", "char": "h", "file": "hut", "placement": "surface",
     "count": 2, "density": 0.3, "max_slope": 3, "min_spacing": 10},
    {"name": "vault", "char": "V", "file": "buried_vault", "placement": "underground",
     "depth_types": ["underground", "caverns"], "depth": [6, 20], "count": 2}
  ]
}
```

### `depth_types`

Each entry is a band of *depth below the surface*: the surface cell of a
column is depth 0, the cell below it depth 1, and so on.

| key | meaning |
| --- | --- |
| `name` | Unique name; liquids, ores and structures refer to it. |
| `char` | Single non-blank character used in text renderings. |
| `depth` | `[from, to]`, inclusive. Bands must be contiguous: the first starts at 0, each next one starts at the previous `to + 1`, and the last must be open-ended (`[n, null]`). Not used when `structure_only` is true. |
| `cave_density` | Optional (0). Fraction of the band's cells to hollow out (0–1); the noise threshold is chosen so that this fraction is met to within a few percent. |
| `structure_only` | Optional (false). The material has no band and never occurs naturally; it is available to structures and to the editors. |
| `id` | Optional. Integer stored in the `depth` channel; defaults to the list position + 1. Air is always 0. |
| `color` | Optional `"#rrggbb"` for the 3-D viewer. |

### `liquids`

| key | applies to | meaning |
| --- | --- | --- |
| `name`, `char`, `id`, `color` | all | As for depth types (`id` is stored in the `liquid` channel, 0 = none). |
| `placement` | all | `sea`, `flood`, `pools`, `pockets` or `none` (see below). |
| `level` | `sea`, `flood` | Absolute `y` (0 ≤ level < dimensions.y). |
| `depth_types` | `pools`, `pockets` (required), `flood` (optional filter) | Depth types the liquid may occur in. |
| `chance` | `pools`, `pockets` | Probability that a pool starts at an eligible floor cell / a pocket starts at an eligible solid cell. |
| `size` | `pools`, `pockets` | Optional (16). Maximum cells per pool or pocket. |
| `height` | `pools` | Optional (1). Maximum layers a pool may stack above its floor. |
| `depth` | `pockets` | Optional `[min, max]` depth-below-surface limits (either may be `null`). |

Placements:

* **`sea`** fills every air cell with `y <= level`. Columns whose surface is
  above the level are dry land. At most one sea per rule set.
* **`flood`** fills every void cell (cave or pocket) with `y <= level` that
  has no liquid yet, optionally only in the listed depth types.
* **`pools`** collect on cave floors. Every empty void cell resting on rock
  (or on the bottom of the world) is a floor cell; with probability
  `chance` a pool starts there and spreads over connected floor cells at
  the same height, then (if `height > 1`) over the empty cells directly
  above, up to `size` cells. Pools may start on top of existing pools.
* **`pockets`** are blobs of liquid encased in solid rock: starting from a
  solid cell, neighbouring solid cells become liquid-filled voids as long as
  all six of their neighbours are rock or part of the same pocket, so a
  pocket never touches a cave, the air or another liquid (the world edge
  counts as rock).
* **`none`**: the liquid is never placed naturally; it exists for structures
  and the editors.

Liquids are applied in list order and a cell keeps the first liquid it
receives. Ores are placed afterwards and never in voids, so a pocket never
overlaps a vein.

### `ores`

| key | meaning |
| --- | --- |
| `name`, `char`, `id`, `color` | As for depth types (`id` is stored in the `ore` channel, 0 = no ore). |
| `depth_types` | Non-empty list of depth-type names the ore may occur in (not required when `structure_only` is true). |
| `chance` | Probability, per eligible solid cell, that a vein starts there. The chances of all ores sharing a depth type must add up to at most 1. |
| `vein_size` | Optional (1). Maximum cells per vein; the vein grows by a random walk through neighbouring eligible cells, so actual veins can be smaller. |
| `depth` | Optional `[min, max]` depth-below-surface limits; either may be `null`. |
| `structure_only` | Optional (false). The ore never spawns naturally; it exists for structures and the editors. |

Ores never spawn in air, voids or liquids, and a cell holds at most one ore.

### `structures`

| key | applies to | meaning |
| --- | --- | --- |
| `name`, `id`, `color` | all | As for depth types (`id` is stored in the `structure` channel, 0 = natural cell). |
| `char` | all | Optional character for the text `structure` view (`S` when absent). |
| `file` or `definition` | all | The structure: a file (absolute, relative to the rule file, relative to the current directory, or a built-in name such as `hut`) or an inline structure object. When a file is loaded its contents are embedded into the parsed document, so saved worlds remain self-contained. |
| `placement` | all | `surface` (default), `underground` or `cave_floor` (see below). |
| `count` | all | Optional (0). Number of placements to attempt per world. |
| `density` | all | Optional (0). Additional placements per 1000 surface columns. |
| `depth_types` | `underground`, `cave_floor` (required) | Depth types the anchor may be placed in. |
| `depth` | `underground`, `cave_floor` | Optional `[min, max]` depth-below-surface limits for the anchor. |
| `rotate` | all | Optional (true). Allow random quarter turns around the vertical axis. |
| `min_spacing` | all | Optional (0). Minimum horizontal distance between the anchors of all structures. |
| `max_slope` | `surface` | Optional (2). Largest allowed height difference of the ground under the footprint. |
| `sink` | `surface` | Optional (0). Number of cells the anchor is lowered into the ground. |
| `level_ground` | `surface` | Optional (true). Fill the ground under the footprint up to the structure's floor. |

Placements:

* **`surface`**: the anchor cell is put on top of the surface at a random
  column (lowered by `sink`), provided the ground under the whole footprint
  differs in height by at most `max_slope`. With `level_ground` the columns
  under the footprint are filled up to the structure's floor with the
  strata appropriate to their new depth, so the structure stands on level
  ground.
* **`underground`**: the anchor is a random solid cell of one of the listed
  depth types within the depth limits.
* **`cave_floor`**: the anchor is a random empty cave cell resting on rock
  in one of the listed depth types.

Each placement is tried up to 60 times at random positions; positions whose
footprint leaves the world, violate the slope or spacing limits or find no
suitable anchor are rejected. Every material a structure uses must exist in
the rule set; a missing material is a validation error.

### Validation

`rules validate FILE` (or `load_rules()` in Python) reports the first
problem found with its location, for example
`depth_types[2]: 'depth' must start at 13 (bands must be contiguous from 0), got 14`
or `structures[0]: structure 'hut' uses materials the rule set does not define: depth type 'planks'`.

## Structures

A structure is a sparse group of cells in a small box, stored as a JSON
file (`world-generator-structure/1`). Each cell refers to a *palette* entry:
a depth type (solid block), a liquid, an ore inside a host block, explicit
air (the world is carved there) or a void. Cells that are not listed leave
the world untouched, so structures can be hollow or irregular.

```json
{
  "format": "world-generator-structure/1",
  "name": "well",
  "description": "A stone well: a ring of stone bricks around a column of water.",
  "size": [3, 4, 3],
  "anchor": [1, 3, 1],
  "palette": [
    {"kind": "depth", "name": "stone_bricks", "char": "B", "color": "#7a7a7a"},
    {"kind": "liquid", "name": "water", "char": "~", "color": "#3b7dd8"},
    {"kind": "air"}
  ],
  "cells": [[0, 0, 0, 0], [0, 0, 1, 0], "..."]
}
```

`size` is the extent along x, y, z; `anchor` is the cell that is put on the
target position (for a surface structure typically a cell of the bottom
layer). Palette entries carry characters and colours so that a structure can
be viewed on its own; when a rule set places the structure, materials are
matched by kind and name against that rule set.

Five structures are built in (`world_generator/structures/`): `hut` (plank
walls, stone floor, door and windows), `well` (stone bricks around water),
`buried_vault` (a hollow stone vault with gold inside), `watchtower` (a
hollow tower with windows and battlements) and `monolith` (an obsidian
pillar). Structure files can be created and edited in the 3-D viewer
(see [Designing structures in the viewer](#designing-structures-in-the-viewer))
or written by hand; `Structure.from_dict` validates them.

## Built-in rule sets

Ordered from fastest to slowest for a cubic world (see
[Performance](#performance); reproduce with `rules list --time 64`). Every
rule set produces a world showing all of its features — every depth type,
caves in every cavern band, every liquid, every ore, every structure and
(with a sea) dry land — at its default size for every seed tested with
`scripts/find_seed.py --rules NAME --seeds 8 --best`.

| # | name | size | liquids and structures | description |
| --- | --- | --- | --- | --- |
| 1 | `flatland` | 32×24×32 | oil pockets in clay, aquifers in bedrock; three obsidian monoliths | Perfectly flat, thin layers, no caves, two ores. Fast; shows the layer structure plainly. |
| 2 | `archipelago` | 72×40×56 | water sea, brine pools in sea-floor caves, tar pockets in sediment | Mostly ocean with sandy islands; copper, tin, gold. Best seen with `--view surface`. |
| 3 | `volcanic` | 64×56×48 | lava sea drowning the lowlands, magma pools in magma chambers | Ash over basalt; sulphur, obsidian, gold. Shows a non-water sea. |
| 4 | `overworld` (default) | 64×64×48 | water sea (lakes), lava pools in the deep, oil pockets underground; huts and a well on the surface, buried vaults below | Rolling hills, soil over stone, one cavern layer, coal / iron / gold / diamond. |
| 5 | `mountains` | 96×72×64 | water pools (mountain lakes) in the upper caverns, lava pools in the lower caverns; watchtowers on the slopes | Tall rough peaks, two separate cavern layers, silver and mithril deep down. |
| 6 | `hollow` | 48×60×48 | water pools, lava pools, magma flooding the abyss, mercury pockets in the shelves | Thin crust over three stacked cavern layers; crystal, glowstone, obsidian. |

The files are in `world_generator/rules/*.json`; copy one to start your own.

## Scripts: interesting seeds and size budgets

Both scripts are in `scripts/` and are run from the repository root.

### `find_seed.py` — a seed that shows everything

```
python scripts/find_seed.py [--rules NAME|FILE] [-x N] [-y N] [-z N]
                            [--seeds N] [--start S] [--random] [--min-cells M]
                            [--best] [--save FILE] [--show] [--quiet]
```

A world is *complete* when every feature the rule set allows is present at
least `--min-cells` times (default 1): every depth type that has a band,
caves in every band with `cave_density > 0`, every naturally placed liquid,
every naturally spawning ore, every structure and, if the rule set has a
sea, at least one column of dry land.

The script first checks statically whether each feature can occur at the
chosen size (a band that starts deeper than the highest possible surface,
an ore confined to such a band, a sea below the lowest surface, pools in a
band without caves, a flood with nothing to fill). If anything is impossible
it prints why and exits with status 1 without generating. Otherwise it
generates worlds for seeds `--start`, `--start + 1`, … (or random seeds with
`--random`), printing which features each world lacks, and stops at the
first complete world; with `--best` it evaluates all `--seeds` worlds and
keeps the complete one whose rarest feature is most abundant. If no world
is complete it lists the features that never appeared, each with a hint,
and exits with status 1. `--save FILE` stores the chosen world, `--show`
renders it, and the final line gives the exact `generate` command to
reproduce it.

### `max_cube.py` — the largest cube in a time budget

```
python scripts/max_cube.py [--rules NAME|FILE | --all] [--seconds X] [--cube N]
                           [--seed S] [--max-n N] [--measurements N] [--quiet]
```

Finds the largest `n` such that an `n×n×n` world generates within
`--seconds` (default 5). It times the smallest valid cube
(`base_height + 1`), extrapolates with cubic scaling, then tightens the
bracket between the largest cube that fit and the smallest that did not,
using at most `--measurements` generations (default 10) and stopping when
the bracket is within 2 %. With `--all` every built-in rule set is measured
and ranked; with `--cube N` an `N³` world is timed per rule set instead.
Results depend on the machine, the seed and background load.

## 3-D viewer

```
./world_viewer.sh                                 # Linux / macOS: main menu
./world_viewer.sh save_test.json --view cave      # open a world directly
world_viewer.bat really_big_world.json            # Windows
./world_viewer_no_OGL.sh / world_viewer_no_OGL.bat   # force the Tk viewer (no OpenGL)
python scripts/world_viewer.py [WORLD.json] [--view ...] [--quality high|low] [--workers N] [--no-gl]
python scripts/world_viewer.py --generate RULES [--seed S]      # generate, then open
python scripts/world_viewer.py --structure FILE [--rules RULES]  # design a structure
```

The launchers start the OpenGL viewer (`scripts/world_viewer.py`, which
requires `pip install -r requirements-viewer.txt`). If `pyglet` or `numpy`
is missing, or no OpenGL window can be created, the Tk viewer
(`scripts/world_viewer_tk.py`) is started instead; it works everywhere but
renders in software.

Started without a file, the viewer shows a **main menu**: open a world file
(system dialog), the most recent files, the world files found in the
current directory and in `generated_worlds/`, generate a new world,
generate again with a new seed (same rules and size as the open world),
world statistics, delete a world file (with confirmation; deleting the open
world returns to the menu), structures (create, open, save), settings, help
and quit. `Esc` opens the same menu while viewing.

**Generate a new world** (`G`) is a form covering everything the command
line can generate: the rule set (built-in, a custom rule file, or the
legacy growth model), the size (prefilled with the rule set's defaults),
the seed (empty = random) and, for the legacy model, the randomise passes
and offset. Digits are typed into the selected field; Backspace deletes.
The world is generated in a worker process, saved to `generated_worlds/`
and opened; invalid input is reported in a message.

### Controls

| input | action |
| --- | --- |
| left-drag | rotate: orbit around the target point (any yaw, pitch −89° … 89°) |
| right-drag, middle-drag, Shift+left-drag | pan: move the target in the view plane |
| mouse wheel, `+` / `-` | zoom in / out towards the pointer (touchpad scroll amounts scale the step) |
| arrow keys (hold) | rotate continuously |
| `W` `S` / `A` `D` (hold) | move the target forward / back and left / right (horizontally) |
| `R` / `F` (hold) | move the target up / down |
| Shift / Ctrl while moving | swift (×4) / precision (×0.2) movement, also for the wheel in fly mode |
| `C`, toolbar `camera` | camera mode: **orbit** (default) or **fly** (perspective only: dragging looks around from the camera's position, `W` `S` `A` `D` move the camera along its own axes including up and down slopes, `R` / `F` move vertically, the wheel moves forward / back). `Home` returns to orbit mode |
| `1` … `6`, `Tab`, toolbar | visible channel: **composite**, **depth**, **cave**, **liquid**, **ore**, **structure** (legacy files: **height**) |
| `[` / `]`, `PgDn` / `PgUp`, toolbar `-` `+`, slider (top right) | horizontal cut: hide every cell above a `y` level |
| `L`, toolbar | face shading (fixed brightness per face direction) on / off |
| `P`, toolbar | perspective / orthographic projection |
| `Q`, toolbar | high / low visual quality |
| `Home`, toolbar `fit` | centre the world and fit it into the window |
| `O` / `G` | open another world file / generate a new world |
| `E`, `B` | edit mode / brush (see [Editing worlds in the viewer](#editing-worlds-in-the-viewer)) |
| `I` | world statistics (of the edited world while editing) |
| `F12`, Shift+`F12` | screenshot of the world only / including the interface, as PNG in `screenshots/` |
| `F1` / `H` | help (press again to close); `Esc` menu |

**Settings** (menu › Settings, stored in `~/.world_viewer_settings.json`
and shared with the Tk viewer): invert horizontal / vertical rotation,
invert horizontal / vertical panning, invert wheel zoom, swap the mouse
buttons, zoom towards the pointer or the centre, mouse rotation speed;
invert the arrow keys, invert `W`/`S`, arrow-key rotation speed, movement
speed; quality, shading, and whether screenshots include the interface;
reset to defaults.

**Channels.** *composite* draws solid rock coloured by depth type plus
liquid-filled cells coloured by liquid (empty voids are holes); *depth*
every cell below the surface by depth type; *cave* only the voids, in one
colour; *liquid* only liquid cells; *ore* only ore cells; *structure* only
cells placed by structures, coloured per structure rule (carved air cells
in a distinct colour). Each material uses exactly one colour, taken from the
rule set's `color` keys or a default palette; the legend lists them. The
panel on the left shows face and vertex counts, the mesh build time and the
number of worker processes; the status bar shows the camera, draw times and
the frame rate.

**Quality.** *High* draws every cell. *Low* first merges blocks of 2×2×2
cells (larger blocks for worlds of millions of cells) into one cell of the
majority material, which keeps very large worlds cheap on weak integrated
graphics.

**Implementation** (`world_generator/glmesh.py`). When the view, cut,
shading or quality changes, the mesh is rebuilt in worker processes — one
per face direction, up to six in parallel (`--workers N`), each holding its
own copy of the world — with numpy: faces between drawn cells and
see-through space are found with array shifts, a flood fill from outside
the world removes the walls of sealed cavities, equal faces along one axis
are merged into rectangles, and the rectangles are uploaded to the GPU as
vertex arrays. Loading, generating and statistics also run in the workers,
so the window never blocks. A frame is a single indexed draw call with a
depth buffer, independent of world size. If worker processes cannot be
started, the viewer falls back to an in-process thread.

The Tk viewer (`scripts/world_viewer_tk.py`) offers the same camera,
channel, cut, shading, projection and quality controls through a menu bar,
but no main menu, generation, editing or structures. It keeps polygon
counts low with merged strips drawn back to front in a painter's order that
is exact for unit cubes (`world_generator/viewer3d.py`). It is adequate for
worlds up to about 100,000 cells on Linux and macOS; on Windows the Tk
canvas itself limits the frame rate.

## Editing worlds in the viewer

Press `E` in the OpenGL viewer to enter edit mode; the viewer fetches the
world's cells from a worker and the status bar shows the edit controls.

| input | action |
| --- | --- |
| `B`, toolbar `brush` | choose a brush: air (remove), empty void (cave), any depth type (rock), any liquid, any ore |
| `,` / `.` | brush size 1, 2 or 3 (a cube of cells; one undo step) |
| hover | the cell under the pointer is outlined in white (with the brush extent), the cells a click would fill in yellow; the status bar names the cell's contents |
| click | place the brush in front of the clicked face, or on the floor of the world box when nothing is hit |
| Ctrl+click | replace the clicked cell |
| right-click | remove the clicked cell (a void below ground, air above) |
| Ctrl+Z | undo the last change |
| Ctrl+S / Ctrl+Shift+S | save to the current file / save as (the heightmap is recomputed from the cells) |
| `E` | leave edit mode; opening another world, deleting it or quitting asks about unsaved edits |

Brush rules (`world_generator/editing.py`): rock clears void, liquid and
ore; a liquid turns a solid cell into a liquid-filled void (above ground it
is liquid in the air, as in a sea); an ore requires solid rock, so an air
cell first becomes rock of the neighbouring stratum and a void is filled in
again. Drags still rotate and pan; only a press and release within a few
pixels counts as a click. Each change rebuilds the mesh in the background:
the workers replay the viewer's edit log, so editing stays responsive on
large worlds.

## Designing structures in the viewer

Menu › *Structures* (or `--structure FILE [--rules RULES]`) starts a
structure-editing session: a small empty world whose materials come from a
rule set — including its structure-only depth types, liquids with placement
`none` and structure-only ores. *New structure…* asks for a name, the
rule set and the size; *Open structure file…* loads an existing structure,
taking the materials from the rule set given with `--rules` or, without
one, from the structure's own palette.

The session is an ordinary edit session with two differences: every painted
cell, including cells painted with *air (carve)*, belongs to the structure,
and the *erase* brush removes a cell from the structure again. The grey
box shows the structure's bounds, the cyan box its anchor (`K` moves the
anchor to the hovered cell), and the *structure* channel view (`6`) shows
exactly the cells that will be saved, carved air included. Ctrl+S writes the
structure file (Ctrl+Shift+S chooses the name); the rule-set editor's
*Edit in 3-D editor* button opens the viewer this way for the rule set
being edited, so a structure can use materials that exist only in a rule
set still under construction.

## Rule-set editor

```
./rules_editor.sh [RULES.json]              # Windows: rules_editor.bat
python scripts/rules_editor.py [RULES.json]
```

A tkinter program (standard library only) for creating and editing rule
files. The tree on the left lists *General*, *Dimensions*, *Terrain*,
*Caves* and the lists of *Depth types*, *Liquids*, *Ores* and *Structures*;
the form on the right edits the selected section or item, with a help text
for every field. Lists offer Add, Remove, Up, Down and Duplicate (new items
receive a free character automatically; a new depth type splits off the end
of the last band, and *Fix depth bands* makes the bands contiguous after
reordering). Fields that do not apply — the level of a liquid that is not a
sea, the band of a structure-only depth type — are hidden. Colours have a
picker, depth-type references are check boxes, and a structure's file field
has *Browse…* and *Edit in 3-D editor*, which creates or opens the structure
in the viewer with the materials of the rule set being edited.

Every change is validated by the rule parser: the status bar and the
*Problems* tab show the first problem with its location (including
structure files that cannot be found and materials that a structure needs
but the rule set lacks), the *JSON* tab shows the document as it will be
saved, and *Preview* (F5) generates a small world (x and z capped at 40)
and shows a text side view of the chosen channel, the legend and the
statistics. *Open in 3-D viewer* generates a world with the current rules
and opens it in the viewer. Ctrl+Z and Ctrl+Y undo and redo (a burst of
typing is one step); the form scrolls in both directions; `File › New from
built-in` starts from any shipped rule set; saving a file with problems
asks for confirmation.

The forms are generated from `world_generator/rules_schema.py`, a table of
fields per section and list (kind, default, limits, help, and the
conditions under which a field applies). A new rule feature therefore needs
the parser change and one schema entry; a test fails while any parser field
is missing from the schema.

## How generation works

Coordinates: `x` and `z` are horizontal, `y` is vertical with `y = 0` at
the bottom. The pipeline (`world_generator/generation.py`) has six stages,
all fed from one seeded random generator in a fixed order, so a given rule
set, size and seed always yields the same world.

1. **Surface.** A 2-D fractal value noise field over `(x, z)` is rescaled
   to `[base_height − amplitude, base_height + amplitude]` and clamped to
   the world; `"generator": "flat"` uses `base_height` everywhere. The
   result is the heightmap: the `y` of each column's surface cell.
2. **Depth types.** For every cell, `depth = surface_y − y`. Cells with
   negative depth are air; all others receive the id of the band containing
   their depth.
3. **Caves.** One 3-D value noise field is created for the whole world. For
   each band with `cave_density > 0`, a random sample of the band's cells
   estimates the noise value at the requested quantile, and every cell of
   the band whose noise is below that threshold becomes a void.
4. **Liquids.** Each liquid rule is applied in order: `sea` fills air up to
   its level, `flood` fills voids up to its level, `pools` roll once per
   cave-floor cell and flood-fill the floor, `pockets` roll once per
   eligible solid cell and grow an encased blob. A cell keeps the first
   liquid it receives.
5. **Ores.** Every solid cell draws one random number. The ores allowed in
   the cell's depth type own consecutive sub-intervals of `[0, 1)` sized by
   their `chance`; a hit starts a vein that random-walks to further eligible
   neighbouring cells.
6. **Structures.** For each structure rule, `count` plus `density`-derived
   placements are attempted; each tries up to 60 random positions that
   satisfy the placement, slope, depth and spacing rules, levels the ground
   if required, and stamps the (possibly rotated) structure's cells into the
   channels, marking them with the rule's id.

## Views and characters

All characters come from the rule set, so `--legend` is the reference for a
given world. Reserved characters: space = air, `caves.char` (default `.`) =
empty void.

| view | block per | rows | columns | each cell shows |
| --- | --- | --- | --- | --- |
| `side` | fixed `z` | `y`, top of the world first | `x` | the selected channel |
| `front` | fixed `x` | `y`, top first | `z` | the selected channel |
| `top` | — | `z` | `x` | surface height as a digit 0–9 (scaled over the world height) |
| `surface` | — | `z` | `x` | composite character of the topmost cell that is not empty air |

Channel meanings in `side` / `front` views:

| `--channel` | air | void (cave / pocket / carved) | solid |
| --- | --- | --- | --- |
| `composite` | `' '` or sea liquid char | liquid char if filled, else cave char | ore char if ore, else depth-type char |
| `depth` | `' '` | depth-type char | depth-type char |
| `cave` | `' '` | cave char | `#` |
| `liquid` | `' '` or liquid char | liquid char if filled, else cave char | `#` |
| `ore` | `' '` | cave char | ore char if ore, else `.` |
| `structure` | `' '` | structure char (`S`) if placed by a structure, else `.` | structure char if placed by a structure, else `.` |

## Library usage

```python
from world_generator import World, load_rules, parse_rules, views

rules = load_rules("overworld")                  # built-in name or path
world = World(rules, x=64, y=64, z=48, seed=42)  # sizes default to rules.dimensions
stats = world.generate()
print(stats.format())                            # the --stats table, structures included

# Per-cell access
print(world.cell(10, 30, 10))                    # {'depth': 3, 'cave': 0, 'liquid': 0, 'ore': 1, 'structure': 0}
print(world.is_solid(10, 30, 10))                # depth > 0 and not a void
print(world.height_at(10, 10))                   # surface y of column (10, 10)

# Bulk access: flat arrays, index (x * Y + y) * Z + z
lava = rules.liquid_by_name("lava").id
lava_cells = world.channels["liquid"].count(lava)

# Renderings
print(views.render_side(world, z=24, channel="structure"))
print(views.legend(rules))

world.save("world.json")
again = World.load("world.json")                 # the rule set comes with the file
custom = parse_rules({...})                      # rules from a dictionary; raises RulesError

# Structures
from world_generator.structures import Structure, MaterialIds, stamp, structure_from_world
hut = Structure.load("world_generator/structures/hut.json")
stamp(world.channels, world.dimensions, hut.rotated(1), MaterialIds(rules, hut), (20, world.height_at(20, 20) + 1, 20), 1)

# Feature search and timing (used by the scripts)
from world_generator.search import find_seed, impossible_features
from world_generator.benchmark import largest_cube, time_cube
result = find_seed(rules, range(20))             # result.best.seed, result.impossible, ...
cube = largest_cube(rules, seconds=2.0)          # cube.best.n, cube.measurements
```

Depth types, liquids, ores and structure rules are dataclasses:
`rules.depth_types`, `rules.liquids`, `rules.ores`, `rules.structures`,
`rules.sea`, `rules.depth_type_by_name(name)`, `rules.depth_type_by_id(id)`,
`rules.liquid_by_name(name)`, `rules.liquid_by_id(id)`, `rules.ore_by_id(id)`,
`rules.structure_by_id(id)`. `world_generator.AIR_ID` (0) and `NO_LIQUID`
(0) identify air in the `depth` channel and "no liquid" in the `liquid`
channel.

## World files

`--save` and `World.save()` write one JSON object:

```json
{
  "format": "world-generator-world/2",
  "dimensions": [64, 64, 48],
  "seed": 42,
  "rules": { "...the full rule set, structure definitions embedded..." },
  "heightmap": [ "x*z integers, index x*Z + z" ],
  "channels": {
    "depth":     [ "x*y*z integers, index (x*Y + y)*Z + z" ],
    "cave":      [ "..." ],
    "liquid":    [ "..." ],
    "ore":       [ "..." ],
    "structure": [ "..." ]
  }
}
```

The embedded rule set makes the file self-describing. Files written before
structures existed lack the `structure` channel and load with that channel
at zero. The default 64×64×48 world is about 1.9 MB. Malformed files are
rejected with a message naming the offending entry. The `legacy` command
uses its own format (`dimensions`, `threshold`, `seed`, `world` as nested
lists).

## Performance

Pure Python, one core, seed 0. Generation time is dominated by cave-noise
sampling (inside bands with `cave_density > 0`), the per-cell liquid and
ore rolls and pocket growth; flat worlds without caves are fastest. Memory
is about 10 bytes per cell plus Python overhead.

| # | rule set | 64³ (262,144 cells) | largest cube within 5 s |
| --- | --- | --- | --- |
| 1 | `flatland` | 0.12 s | 245³ = 14.7 M cells |
| 2 | `archipelago` | 0.18 s | 231³ = 12.3 M cells |
| 3 | `volcanic` | 0.40 s | 196³ = 7.5 M cells |
| 4 | `overworld` | 0.50 s | 181³ = 5.9 M cells |
| 5 | `mountains` | 0.71 s | 161³ = 4.2 M cells |
| 6 | `hollow` | 0.77 s | 156³ = 3.8 M cells |

Measured with `rules list --time 64` and `scripts/max_cube.py --all
--seconds 5` on one machine; absolute figures vary between machines.
Because `base_height` is absolute, larger cubes contain proportionally more
air above the surface, so only the ranking is meaningful across sizes.

## The legacy growth model

The project began as a single-value generator in which values grow along
one axis with a probability that depends on the value below and on
populated diagonal neighbours. It remains available as
`python -m world_generator legacy ...` and as the `WorldMap` class:

```
python -m world_generator legacy --seed 42 -x 4 -y 3 -z 5 --legend
python -m world_generator legacy --seed 7 --randomise 3 --randomise-offset 0 --simultaneous --save w.json
python -m world_generator legacy --load w.json --axis k
```

Its options (`-x -y -z`, `--seed`, `--threshold`, `--randomise N`,
`--randomise-offset D`, `--simultaneous`, `--no-clamp`, `--axis i|j|k`,
`--print-rows`, `--legend`, `--quiet`, `--save`, `--load`) are unchanged
since version 1; see `legacy -h`. Its output for a given seed is identical
to the original program and is covered by a regression test. Legacy worlds
can be generated from the viewer and opened in it (a single `height` view).

## Project layout and tests

```
World_Generator.py            legacy entry point / re-exports
save_test.json                example world (overworld, seed 42) for the viewer
world_viewer.sh, world_viewer.bat            launchers for the 3-D viewer (main menu without a file)
world_viewer_no_OGL.sh, world_viewer_no_OGL.bat   the same, forcing the Tk viewer
rules_editor.sh, rules_editor.bat            launchers for the rule-set editor
pyproject.toml                optional pip install (world-generator command)
requirements-viewer.txt       pyglet and numpy (OpenGL viewer only)
scripts/
    find_seed.py              seed search for complete worlds
    max_cube.py               largest cube within a time budget; ranking by speed
    world_viewer.py           3-D viewer: OpenGL (pyglet), numpy meshing in worker processes
    world_viewer_tk.py        3-D viewer: tkinter fallback
    rules_editor.py           rule-set editor (tkinter), forms generated from rules_schema.py
world_generator/
    __init__.py               public API
    __main__.py               python -m world_generator
    cli.py                    commands generate, view, rules, legacy
    rules.py                  rule-set dataclasses, validation, loading
    structures.py             structure files, rotation, stamping, extraction
    world.py                  World container: channels, statistics, save / load
    generation.py             pipeline: heightmap, depth types, caves, liquids, ores, structures
    noise.py                  fractal value noise, 2-D and 3-D
    views.py                  text renderings and legend
    search.py                 feature list, impossibility check, seed search
    benchmark.py              cube timing and largest-cube search
    viewer3d.py               viewer geometry: materials, camera, strips and painter's order
    glmesh.py                 numpy meshing and worker-process entry points for the OpenGL viewer
    editing.py                cell editing: brushes, picking, undo, structure mode
    viewer_settings.py        settings file shared by both viewers
    rules_schema.py           declarative description of the rule format for the editor
    rules/*.json              built-in rule sets
    structures/*.json         built-in structures
    worldmap.py, stats.py, rendering.py, storage.py   legacy growth model and JSON helpers
tests/                        unittest suite (159 tests; GUI tests are skipped without a display or pyglet)
```

Run the tests with:

```
python -m unittest discover -s tests -t .
```

## Changes

### 3.7 — structures

* Structures: JSON structure files, the `structures` rule section with
  surface, underground and cave-floor placement, ground levelling,
  rotation, spacing and slope limits, structure-only materials, the new
  `structure` channel and view, five built-in structures used by three
  rule sets.
* Viewer: structure-editing sessions (create, open, save, anchor), clicks on
  the floor of the world box, outlines for the brush extent, swift and
  precision movement with Shift and Ctrl, screenshots of the world only.
* Rule-set editor: structure list with file browsing and *Edit in 3-D
  editor*, structure-only flags, placement `none`.
* Fixes: after deleting the open world the viewer could no longer quit or
  load (an internal flag was set to a wrong type); outline boxes indexed the
  wrong vertices when several were drawn; "save as" did not record the new
  file as recent; the rule-set editor could carry an undo step across
  documents.

### 3.6 — fly camera, hover outline, quality of life

* Viewer: fly camera mode, hovered-cell outline and description, brush
  sizes, world statistics, screenshots, recent files, regeneration with a
  new seed, deletion of world files.
* Rule-set editor: undo / redo, horizontal scrolling, preview channel.
* `pyproject.toml` (`pip install -e .` provides the `world-generator` command).

### 3.5 — rule-set editor, world editing

* Form-based rule-set editor generated from `rules_schema.py`, with live
  validation, a text preview and a link to the viewer.
* Edit mode in the OpenGL viewer with brushes, picking, undo and saving;
  workers replay the edit log before meshing. `--generate RULES [--seed S]`.

### 3.4 — viewer fixes, cut slider, generation form

* Held camera keys did not work in the OpenGL viewer (handler order); the
  help overlay failed on Windows (font lookup). Cut slider, `--no-gl` and
  the `world_viewer_no_OGL` launchers; the generation form covers every
  command-line option.

### 3.3 — OpenGL viewer, worker processes, launchers

* OpenGL viewer with numpy meshing in worker processes, main menu and
  overlay help; the Tk viewer became the fallback. Launchers, shared
  settings, Tk layout fixes.

### 3.2 — viewer performance, settings, quality modes

* Faster Tk rendering (merged strips, reused canvas items), complete frames
  only, high / low quality, accessibility settings, wheel zoom towards the
  pointer.

### 3.1 — 3-D viewer

* Tk viewer with orbit / zoom / pan camera, channel switching and horizontal
  cut; optional `color` keys in rule sets.

### 3.0 — liquids, feature search, benchmarks

* `liquid` channel with sea, flood, pool and pocket placements; rule format
  `world-generator-rules/2` and world format `world-generator-world/2`;
  `find_seed.py`, `max_cube.py`, `rules list --time`; the `volcanic` rule
  set.

### 2.0 — rule-driven multi-channel worlds

* `World` with integer channels in flat arrays, the rule-driven pipeline,
  the `rules` command, built-in rule sets, text views, statistics and
  self-describing world files; the original generator moved to `legacy`.

### 1.0 — clean-up of the original single file

* Generation output for a given seed was kept identical while boundary
  handling, probability clamping, statistics, command-line validation and
  file loading were corrected.

## Ideas for future work

* Liquid flow, springs and rivers; feature interactions in rules.
* Further terrain generators (ridged noise, terraces, erosion), gradient
  noise, biomes.
* Structure features: weighted variants, attachment rules between
  structures, mirrored placement.
* Editor tools: selections, fill and copy, brushes larger than three cells.
* Image export and a colour terminal renderer.

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
