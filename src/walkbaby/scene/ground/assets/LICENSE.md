# Ground textures

The ten ground surfaces are photographs of real materials, vendored here so the
scene looks like the room it imitates and does not depend on the network.

All of them are **CC0** (public domain dedication), so no attribution is
required; the sources are listed anyway so the provenance is on record. The
size is the area the photograph covers in the real world, which is what the
scene tiles it at.

| Style | Source | Asset | Size |
| --- | --- | --- | --- |
| `concrete` | Poly Haven | `concrete_floor_worn_001` | 3.0 m |
| `wood` | Poly Haven | `laminate_floor_02` | 1.7 m |
| `tile` | Poly Haven | `floor_tiles_06` | 3.0 m |
| `marble` | Poly Haven | `marble_01` | 1.5 m |
| `carpet` | ambientCG | `Carpet016` | 1.7 m |
| `asphalt` | Poly Haven | `asphalt_02` | 3.0 m |
| `grass` | Poly Haven | `sparse_grass` | 2.0 m |
| `steel` | ambientCG | `DiamondPlate001` | 0.6 m |
| `rubber` | ambientCG | `Rubber003` | 0.75 m |
| `epoxy` | Poly Haven | `painted_concrete_02` | 4.0 m |

Poly Haven: <https://polyhaven.com> — every texture is CC0.
ambientCG: <https://ambientcg.com> — every material is CC0.

The sizes are the ones the sources publish, except `steel`: ambientCG lists no
size for `DiamondPlate001`, so 0.6 m is read off the photograph's twelve
treads across at the usual tread pitch.

The files are the 1K diffuse maps, stored as 8-bit PNG, because MuJoCo's file
textures only read PNG. They are all 1024x1024.
