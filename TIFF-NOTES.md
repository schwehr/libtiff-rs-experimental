
## Format Specifications & References

### TIFF (Tagged Image File Format)

*   **Wikipedia**:
    *   [TIFF on Wikipedia](https://en.wikipedia.org/wiki/TIFF)
    *   [LibTIFF on Wikipedia](https://en.wikipedia.org/wiki/Libtiff)
*   **TIFF Revision 6.0 Specification (Adobe Developers Association, June 3,
    1992)**:
    *   [TIFF 6.0 Specification (OSGeo LibTIFF Archive)](https://download.osgeo.org/libtiff/doc/TIFF6.pdf)
    *   [TIFF 6.0 Specification (ITU mirror)](https://www.itu.int/itudoc/itu-t/com16/tiff-fx/docs/tiff6.pdf)
    *   [Adobe Developer TIFF 6.0 Specification](https://web.archive.org/web/20220310204057/https://developer.adobe.com/content/dam/udp/en/open/standards/tiff/TIFF6.pdf)
*   **TIFF Technical Notes & Specification Supplements**:
    *   **Supplement 1 — Adobe PageMaker® 6.0 TIFF Technical Notes (September
        14, 1995)**: Incorporates Aldus/Adobe Technical Notes 1-4 covering
        `SubIFDs` / TIFF Trees (`Tag 330`), Clipping Paths (`Tags 343-345`),
        Indexed Images (`Tag 346`), `ICCLab` / `ITULab`
        (`PhotometricInterpretation = 9, 10`), and OPI (`Tags 351, 32781`).
        *   [TIFFPM6.pdf (Wayback Machine — Adobe Developer Archive)](https://web.archive.org/web/20161101052612/http://partners.adobe.com/public/developer/en/tiff/TIFFPM6.pdf)
        *   [TIFFPM6.pdf (Wayback Machine — Adobe I/O Archive)](https://web.archive.org/web/20180810205521/https://www.adobe.io/content/udp/en/open/standards/TIFF/_jcr_content/contentbody/download_1704706507/file.res/TIFFPM6.pdf)
        *   [TIFFPM6.pdf (AlternaTIFF Mirror)](https://www.alternatiff.com/resources/TIFFPM6.pdf)
    *   **Draft TIFF Technical Note #2 (March 17, 1995)**: Replaces the flawed
        TIFF 6.0 Section 22 JPEG-in-TIFF design (`Compression = 6`) with
        new-style JPEG-in-TIFF (`Compression = 7`, `JPEGTables` `Tag 347`).
        *   [Draft TIFF Technical Note #2 (LibTIFF Documentation)](https://libtiff.gitlab.io/libtiff/specification/technote2.html)
        *   [TIFFTechNote2.html (OSGeo LibTIFF Archive)](https://download.osgeo.org/libtiff/doc/TIFFTechNote2.html)
    *   **Supplement 2 — Adobe Photoshop® TIFF Technical Notes (March 22,
        2002)**: Formalizes JPEG (`Compression = 7`), Deflate/Zlib
        (`Compression = 8`), `ImageSourceData` (`Tag 37724`), and `CIELab` /
        `ICCLab` updates.
        *   [TIFFphotoshop.pdf (Wayback Machine — Adobe Developer Archive)](https://web.archive.org/web/20160607114746/http://partners.adobe.com/public/developer/en/tiff/TIFFphotoshop.pdf)
        *   [TIFFphotoshop.pdf (AlternaTIFF Mirror)](https://www.alternatiff.com/resources/TIFFphotoshop.pdf)
    *   **Adobe Photoshop® TIFF Technical Note 3 (April 8, 2005)**: Defines
        floating-point horizontal differencing compression predictors
        (`Predictor = 3`, `Tag 317`) as well as 16-bit (`HALF`) and 24-bit IEEE
        floating-point sample formats (`SampleFormat = 3`).
        *   [TIFFTN3d1.pdf (Chris Cox Author Archive)](http://chriscox.org/TIFFTN3d1.pdf)
        *   [TIFFTN3d1.pdf (Wayback Machine Archive)](https://web.archive.org/web/20240518150648/http://chriscox.org/TIFFTN3d1.pdf)
*   **LibTIFF References**:
    *   [LibTIFF Documentation](https://libtiff.gitlab.io/libtiff/)
*   [TIFF Tag Reference (Library of Congress)](https://www.loc.gov/preservation/digital/formats/content/tiff_tags.shtml)
*   [Aware Systems Archive](https://web.archive.org/web/20060615021542/http://www.awaresystems.be/imaging/tiff.html)

### GeoTIFF

*   **Wikipedia**:
    *   [GeoTIFF on Wikipedia](https://en.wikipedia.org/wiki/GeoTIFF)
*   **OGC GeoTIFF Standard (Version 1.1, OGC 19-008r4)**:
    *   [OGC GeoTIFF Standard Overview](https://www.ogc.org/standards/geotiff)
    *   [OGC GeoTIFF Standard v1.1 Specification (HTML)](https://docs.ogc.org/is/19-008r4/19-008r4.html)
    *   [OGC GeoTIFF Standard v1.1 Specification (PDF)](http://docs.opengeospatial.org/is/19-008r4/19-008r4.pdf)
*   **Historical GeoTIFF Specification (Version 1.0)**:
    *   [GeoTIFF Format Specification 1.0 (MapTools Archive)](http://geotiff.maptools.org/spec/geotiffhome.html)
*   **OGC Tag Register**:
    *   [OGC GeoTIFF Tag Register](http://www.opengis.net/def/geotiff-tag)
*   **LibGeoTIFF**:
    *   [LibGeoTIFF Repository (OSGeo)](https://github.com/OSGeo/libgeotiff)

### BigTIFF

*   **Wikipedia**:
    *   [BigTIFF on Wikipedia](https://en.wikipedia.org/wiki/TIFF#BigTIFF)
*   **LibTIFF Implementation**:
    *   [LibTIFF BigTIFF Design & Specification](https://libtiff.gitlab.io/libtiff/specification/bigtiff.html)
*   **OGC Community Standard**:
    *   [OGC BigTIFF Community Standard Repository](https://github.com/opengeospatial/BigTIFF)

### GDAL and GDAL Drivers

*   **Wikipedia**:
    *   [GDAL on Wikipedia](https://en.wikipedia.org/wiki/GDAL)
*   **GDAL GeoTIFF Driver (`GTiff`)**:
    *   [GDAL GTiff Driver Documentation](https://gdal.org/drivers/raster/gtiff.html)
*   **GDAL COG Driver (`COG`)**:
    *   [GDAL Cloud Optimized GeoTIFF Driver Documentation](https://gdal.org/drivers/raster/cog.html)
*   **Using GDAL**:
    *   **linux binaries**: `sudo apt install gdal-bin`

### Cloud Optimized GeoTIFF (COG) Specifications

*   **COG Community & OGC Standards**:
    *   [Cloud Optimized GeoTIFF (cogeo.org)](https://cogeo.org/)
    *   [OGC Cloud Optimized GeoTIFF Standard (OGC 21-026)](https://docs.ogc.org/is/21-026/21-026.html)

### GeoTools TIFF / GeoTIFF Support

*   **Wikipedia**:
    *   [GeoTools on Wikipedia](https://en.wikipedia.org/wiki/GeoTools)
*   **GeoTools GeoTIFF Plugin (`gt-geotiff`)**:
    *   [GeoTools GeoTIFF Plugin User Guide](https://docs.geotools.org/latest/userguide/library/coverage/geotiff.html)
        ([Stable Guide](https://docs.geotools.org/stable/userguide/library/coverage/geotiff.html))
    *   [GeoTools GeoTIFF Javadoc (`org.geotools.gce.geotiff`)](https://docs.geotools.org/latest/javadocs/org/geotools/gce/geotiff/package-summary.html)
*   **GeoTools Coverage & ImageIO Support**:
    *   [GeoTools Grid Coverage Module (`gt-coverage`)](https://docs.geotools.org/latest/userguide/library/coverage/index.html)
    *   [ImageIO-Ext Project (GeoSolutions)](https://github.com/geosolutions-it/imageio-ext)
        (underlying library for GeoTools TIFF / BigTIFF / GDAL Image I/O)
    *   ImageIO-Ext TIFF Plugin

### Java Advanced Imaging (JAI) TIFF Support

*   **Wikipedia**:
    *   [Java Advanced Imaging on Wikipedia](https://en.wikipedia.org/wiki/Java_Advanced_Imaging)
*   **JAI & Image I/O TIFF Plugins**:
    *   [Oracle Java Advanced Imaging (JAI) API](https://www.oracle.com/java/technologies/advanced-imaging-api.html)
    *   [JAI Image I/O Core (`jai-imageio-core`)](https://github.com/jai-imageio/jai-imageio-core)
        (standalone continuation of JAI Image I/O TIFF plugin)
    *   [JDK TIFF Image I/O Plugin (`javax.imageio.plugins.tiff`)](https://docs.oracle.com/en/java/javase/11/docs/api/java.desktop/javax/imageio/plugins/tiff/package-summary.html)

### Projections & Coordinate Reference Systems (CRS)

*   **PROJ (Cartographic Projections and Coordinate Transformations)**:
    *   [PROJ on Wikipedia](https://en.wikipedia.org/wiki/PROJ)
    *   [PROJ Official Website](https://proj.org/)
    *   [PROJ Project Repository (OSGeo)](https://github.com/OSGeo/PROJ)
*   **GeoTools Coordinate Reference Systems (CRS)**:
    *   [GeoTools Referencing Module Overview](https://docs.geotools.org/latest/userguide/library/referencing/index.html)
    *   [GeoTools CoordinateReferenceSystem User Guide](https://docs.geotools.org/latest/userguide/library/referencing/crs.html)
    *   [GeoTools CRS Class (`org.geotools.referencing.CRS`) Javadoc](https://docs.geotools.org/latest/javadocs/org/geotools/referencing/CRS.html)
*   **Apache Spatial Information System (SIS)**:
    *   [Apache SIS Official Website](https://sis.apache.org/)

### Validation & Characterization Tools

*   **validate COG**: `validate_cloud_optimized_geotiff`
*   **libtiff**:
    *   **Install**: `sudo apt install libtiff-tools`
    *   `tiffinfo --help`
*   **imagemagick**:
    *   [ImageMagick Command Line Tools](https://imagemagick.org/command-line-tools/)
    *   **Install**: `sudo apt-get install imagemagick`
    *   **Commands**: `identify`, `compare`, `convert`
*   **JHOVE (JSTOR/Harvard Object Validation Environment)**:
    *   **Install**: `sudo apt install jove`
    *   [JHOVE on Wikipedia](https://en.wikipedia.org/wiki/JHOVE)
    *   [JHOVE Project Home](https://jhove.openpreservation.org/)
    *   [JHOVE TIFF Module](https://jhove.openpreservation.org/modules/tiff/)
        (validation and characterization for TIFF and GeoTIFF)
*   **QGIS**:
    *   [QGIS](https://qgis.org/)
    *   **Install**: `sudo apt install qgis`
    *   [Earth Engine Plugin for QGIS](https://plugins.qgis.org/plugins/ee_plugin/)

### Useful sample images

## Glossary

### TIFF Core Concepts

*   **Image File Directory (IFD)**:
    The fundamental metadata structure in a TIFF file. An IFD contains a
    2-byte count of tag entries, followed by an array of 12-byte directory
    entries (in classic TIFF; 20-byte in BigTIFF), and concludes with a 4-byte
    (or 8-byte) byte offset pointing to the next IFD (or 0 if there are no
    subsequent directories). Each IFD describes one image, sub-image, or
    overview level, containing tags such as image dimensions, compression, data
    offsets, and photometric interpretation.
*   **SubIFD**:
    An IFD pointed to by tag 330 (`SubIFDs`), used to organize child images
    (such as multi-resolution overview pyramids or transparency masks) in a
    tree structure rather than linking them sequentially in a single linear
    chain of IFDs via the next-IFD offset pointer.
*   **BigTIFF** and **Magic Number**:
    An extension of the classic TIFF 6.0 format designed to bypass the 4 GB
    file size limitation imposed by 32-bit offsets. BigTIFF uses 64-bit offsets
    and byte counts, 8-byte word alignments, 20-byte IFD entries, and a header
    version number of 43 (`0x002B`) instead of classic TIFF's 42 (`0x002A`).
*   **Strip (Stripping)**:
    A one-dimensional partitioning of raster image data into horizontal slices
    that span the full width of the image. Described by tags `RowsPerStrip`
    (278), `StripOffsets` (273), and `StripByteCounts` (279).
*   **Tile (Tiling)**:
    A two-dimensional partitioning of raster image data into regular rectangular
    blocks of uniform width and length. Described by tags `TileWidth` (322),
    `TileLength` (323), `TileOffsets` (324), and `TileByteCounts` (325).
    Tiling allows efficient random access, selective decompression, and spatial
    sub-window reads without decoding entire scan lines or images.
*   **PlanarConfiguration**:
    Tag 284 defining how multi-band sample data is arranged in storage:
    *   *Chunky (Contiguous, 1)*: Pixel components are interleaved per pixel
        (e.g., RGBRGBRGB...).
    *   *Planar (Separate, 2)*: Each band/channel is stored in separate planes
        (e.g., all Red bytes, followed by all Green bytes, then Blue bytes).
*   **PhotometricInterpretation**:
    Tag 262 indicating the color space or intended optical interpretation of the
    pixel samples (e.g., `WhiteIsZero`, `BlackIsZero`, `RGB`, `PaletteColor`,
    `TransparencyMask`, `CMYK`, `YCbCr`).
*   **Predictor**:
    Tag 317 specifying a mathematical transformation applied across sample
    values prior to compression (such as LZW or Deflate/Zlib) to maximize
    repetition and improve compression efficiency:
    *   *None (1)*: No prediction.
    *   *Horizontal differencing (2)*: Replaces each sample value with the
        difference between it and the preceding sample on the same line.
    *   *Floating point (3)*: Defined in *Adobe Photoshop® TIFF Technical Note
        3* (2005). Reorders IEEE floating point bytes (grouping sign and
        exponent bytes together in big-endian order across each row, followed by
        mantissa bytes) before horizontal byte differencing.
*   **SampleFormat**:
    Tag 339 specifying the numerical interpretation of data samples (e.g.,
    `1 = Unsigned integer`, `2 = Signed integer`,
    `3 = IEEE floating point`, `4 = Undefined`).
*   **Byte Order (Endianness)**:
    Defined in the first two bytes of the 8-byte TIFF file header:
    *   `II` (`0x4949`, `little-endian` / Intel format)
    *   `MM` (`0x4D4D`, `big-endian` / Motorola format)

### GeoTIFF Concepts

*   **GeoKey (GeoKeyDirectory)**:
    A sub-tag architecture defined within TIFF tag 34735
    (`GeoKeyDirectoryTag`) that stores geospatial metadata (projections,
    coordinate reference systems, datums, ellipsoids, units) in a compact,
    indexed key-value registry. Large numerical parameter arrays and text labels
    are stored in accompanying tags `GeoDoubleParamsTag` (34736) and
    `GeoAsciiParamsTag` (34737).
*   **ModelTiepointTag**:
    Tag 33922 providing a set of point correspondences mapping raster space
    indices `(I, J, K)` to model/geospatial space coordinates `(X, Y, Z)`. Used
    to anchor image pixels to a geographic or projected reference frame.
*   **ModelPixelScaleTag**:
    Tag 33550 specifying the pixel size `(ScaleX, ScaleY, ScaleZ)` in model
    units. Used in conjunction with a single tie point to establish an
    axis-aligned raster georeference without rotation.
*   **ModelTransformationTag**:
    Tag 34264 defining a complete 4x4 affine transformation matrix mapping
    raster pixel/line coordinates directly to model space, supporting arbitrary
    scale, shear, and rotation.
*   **Raster Space vs. Model Space**:
    *   *Raster Space*: The discrete coordinate space of the image pixels,
        referenced by column index `I` and row index `J`.
    *   *Model Space*: The continuous real-world coordinate reference system
        (CRS), such as UTM easting/northing or geographic latitude/longitude.
*   **PixelIsArea vs. PixelIsPoint (GTRasterTypeGeoKey)**:
    GeoKey 1025 establishing the spatial registration raster convention:
    *   *PixelIsArea (default, 1)*: A pixel represents a grid cell covering a
        rectangular area; `(0, 0)` in raster space corresponds to the top-left
        outer boundary corner of the top-left pixel.
    *   *PixelIsPoint (2)*: A pixel represents a discrete point sample located
        at the center of the grid cell; `(0, 0)` in raster space corresponds to
        the geometric center of the top-left pixel.
*   **GDAL NoData (`GDAL_NODATA`)**:
    Tag 42113 containing an ASCII string representation of the sentinel
    numeric value used to represent missing, masked, or nodata pixels.

### Cloud Optimized GeoTIFF (COG) Concepts

*   **Cloud Optimized GeoTIFF (COG)**:
    A GeoTIFF file structured specifically for performant streaming and partial
    retrieval over the web using HTTP GET Range requests. A compliant COG
    requires internal tiling, reduced-resolution overviews (pyramids), and an
    optimized byte layout with all metadata and IFD headers clustered at the
    beginning of the file.
*   **Overview (Decimation / Pyramid)**:
    Downsampled, lower-resolution versions of the primary full-resolution
    imagery (e.g., 2x, 4x, 8x, 16x subsampled) embedded as subsequent IFDs or
    SubIFDs in the file. Enables web clients to fetch low-resolution previews
    or coarse zoom levels by reading a fraction of the total file data.
*   **HTTP Range Requests**:
    HTTP/1.1 feature (`Range: bytes=start-end`) used by cloud readers to read
    only the specific IFD metadata or individual tiles needed for the client's
    current viewport, eliminating the need to download the full GeoTIFF file.
*   **Ghost Area / Ghost Headers**:
    A structural technique popularized by GDAL's COG driver where all IFDs
    (including overviews) and their associated tag data are placed within the
    initial bytes of the file (often within the first 16-32 KB), allowing a
    cloud client to fetch all image metadata in a single initial HTTP range
    request before querying tile data.
