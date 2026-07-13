# `maps/`

ESRI Shapefiles for German administrative and BBSR analytical regions.

```
maps/
├── vg250_01-01.gk3.shape.ebenen/
│   └── vg250_ebenen_0101/VG250_*.{shp,shx,dbf,prj,cpg}
├── vg5000_12-31.utm32s.shape.ebenen/
│   └── vg5000_ebenen_1231/VG5000_*.{shp,shx,dbf,prj,cpg}
└── germany_regions.shape/
    └── ge250/<layer>/<LAYER>250.{shp,shx,dbf,prj,cpg}
```

## Shapefile set

Each layer is a standard ESRI Shapefile and must keep all sidecar files together:

| Ext | Content |
|-----|---------|
| `.shp` | Geometry |
| `.shx` | Geometry index |
| `.dbf` | Attribute table |
| `.prj` | Coordinate reference system |
| `.cpg` | Attribute encoding |

## VG250 / VG5000 administrative level suffixes (`VG250_*` / `VG5000_*`)

| Suffix | Level |
|--------|-------|
| `STA` | Staat (country) |
| `LAN` | Land (federal state) |
| `RBZ` | Regierungsbezirk |
| `KRS` | Kreis (county) |
| `VWG` | Verwaltungsgemeinschaft |
| `GEM` | Gemeinde (municipality) |
| `LI` | Boundary lines |
| `PK` | Points |

## BBSR layers (`germany_regions.shape/ge250/<layer>/`)

| Dir | File | Region |
|-----|------|--------|
| `amr` | `AMR250.shp` | Arbeitsmarktregionen |
| `ror` | `ROR250.shp` | Raumordnungsregionen |
| `krg` | `KRG250.shp` | Kreisregionen |
| `bkr` | `BKR250.shp` | Braunkohlereviere |
| `ggr` | `GGR250.shp` | Großstadtregionen |
| `kmr` | `KMR250.shp` | BBSR region layer |
| `mbe` | `MBE250.shp` | Mittelbereiche |
| `rg`  | `RG250.shp`  | Reisegebiete |
| `vrm` | `VRM250.shp` | Verdichtungsräume MKRO |
