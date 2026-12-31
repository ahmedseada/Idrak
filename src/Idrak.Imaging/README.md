# Idrak.Imaging

Images for Idrak (no dependencies beyond Idrak): PNG, JPEG, BMP and Netpbm decoders and encoders written in C#, JPEG 2000,
JBIG2 and CCITT fax decoders, Pillow's resampling, filters and enhancements byte for byte, the preprocessors of image
models (resize, crop, rescale, normalize, on the device too), chat image decoding, sample augmentations and image-folder
datasets. Fonts read (TrueType, CFF, Type 1) and written (TrueType), and the pieces documents are drawn and written with:
any document page drawn to pixels, text set in any script for a form field, pages of shapes written as vector PDF
(Idrak.Data reads and writes the files).

## Install

```bash
dotnet add package Idrak.Imaging
```

## What is in the package

| Area | What is there |
|------|---------------|
| Codecs | `PngCodec`, `JpegCodec` (baseline and progressive, decoded to Pillow's RGB; a file of one scan decoded a strip of MCU rows at a time, so a large image costs its pixels and a strip), `BmpCodec`, `NetpbmCodec`; the codecs of scanned documents: "jpeg2000" (JP2 files and raw codestreams: both wavelets, every progression, tiles, precincts, layers, regions of interest, 1 to 16 bits, palettes, opacity), "jbig2" (files, and the segments a PDF holds: generic, refinement, symbol, text, pattern and halftone regions in both codings) and "ccitt" (Group 3 and 4 fax data, which has no file of its own); a container hands its parameters over and takes the samples as stored through `IImageCodec.DecodeSamples`; `PngEncoder`, `JpegEncoder`, `NetpbmEncoder`; registered in `ImageCodecs` and `ImageEncoders` (encoders "png", "jpeg", "netpbm"; Idrak.Abstraction) when the registry is first used, so `ImageCodecs.Decode(path)` reads them and `ImageEncoders.Save(path, image)` writes them |
| Transforms | `PillowImageOps` (resize with Pillow's filters, rank filters, blur, blends, point maps), the named transforms of `ImageTransforms` ("grayscale", "max_width", "contrast", ...), scan degradations ("rotate", "perspective", "noise", "speckle", "fade", "tint", "stain", "lowres", "bleed"; seeded) and effects on the letters themselves in any script ("ink-weight": strokes heavier or lighter, "stretch": letters narrower or wider, "glyph-ink": each letter at its own strength, "glyph-jitter": letters off their line, "dot-loss" and "char-loss": dots and letters lost), mixed by the scan profiles of `ScanProfiles` ("clean", "office", "old", "fax", or one written as text) |
| Preprocessing | `ImagePreprocessor`: a model family's resize, crop, rescale and normalization from its preprocessor config, on the host or the device |
| Chat images | `ChatImageDecoder`: the images of a chat request (data URLs, files, bytes) decoded once |
| Fonts | `OpenTypeFormat` ("opentype": .ttf, .otf and .ttc with TrueType or CFF outlines, in C#; registered in `FontFormats`), "cff" (a bare CFF program) and "type1" (PFB, PFA, and a PDF's embedded Type 1 program: eexec, subroutines, flex, accents), read by their first bytes with their glyph names and built-in encodings, `TrueTypeWriter` ("truetype" in `FontWriters`: any face as a .ttf, whole or a subset that keeps its glyph ids, with its layout tables and their closure or without them; a legacy font's mapped face is converted once into a complete TrueType font and kept by `FontCache`, `IDRAK_FONT_CACHE`; WOFF, read and written, comes from the `Idrak.Imaging.Plugins` package, a plug-in on these registries), `CoverageRasterizer` ("coverage": exact area coverage, unhinted; in `OutlineRasterizers`); text shaping in `TextShapers` ("general" for every script, "arabic" for the joining scripts: HarfBuzz's OpenType path, every GSUB and GPOS lookup kind) with the Unicode bidirectional algorithm (`Bidi`, UAX #9 complete with embeddings, isolates and paired brackets, checked against the Unicode conformance files) and `ArabicPresentationForms` (shaping to presentation forms for terminals and fonts without layout tables), glyph for glyph as HarfBuzz on real Arabic fonts (Amiri, Cairo, Reem Kufi, IBM Plex Sans Arabic, Tajawal); `OpenTypeFeatures` (a font's layout features for a script); `TextLayout` (lines: wrapping, direction, alignment, justification, fallback fonts) and `TextRenderer` |
| Pages | the page layouts of `PageLayouts` ("letter": an official letter with a three-place header, emblem, rule, subject, body, signature block with a pen-drawn signature, stamp and footer, the emblem, stamp and signature shape profiles drawn by pens; "plain"): a `PageContent` drawn in a `PageStyle`, every choice from the page's seed, with its text in reading order; paragraphs of several kinds (`PageContent.BodyStyles`: each its font, size, colour, alignment and distance) stand in the regions of the "shapes" layout's text steps, and `TextColumn` sets them in a column and says how much of a text it holds |
| Documents | the page drawer "coverage" (`DocumentPageDrawers`: any `DocumentPage`, whatever format read it, drawn to pixels), the text setter "shaped" (`DocumentTextSetters`: text set into lines of placed glyphs in any script, as a form field's appearance needs), `DocumentShapes` and `DocumentShapeStyle` (a page of shapes and laid-out text written through any `IDocumentPageBuilder` as vector paths and real text); see "Documents" below |
| Training | `ImageFolderSource` (class folders, and the "images" source of `SampleSources`), augmentations for the `DataLoader` (`RandomFlip`, `RandomShift`, `RandomRotation`, `GaussianNoise`; "flip" and "shift" in `Augmentations`) |

## Your own scan or paper effect

Every effect a synthetic page gets is an `IImageTransform` in the `ImageTransforms` registry, the library's own
included, so an effect of yours is one class and one registration. It is then usable by name wherever the library's
are: in a scan profile's text (`ScanProfile`, `--scan "coffee=1..3@0.4"`), in `ScanProfiles` as a look of its own, and
in any image pipeline.

```csharp
ImageTransforms.Register(new CoffeeRing());                    // Name "coffee", Keys ["seed"], Check, Apply
ScanProfiles.Register(new ScanProfile("cafe", "coffee=1..3@0.5,blur=0.3..0.8@0.3", "rings from a cup"));
```

From the command line, put the registration in a plug-in (`IdrakPlugin`) of an assembly that declares its package
(`[assembly: IdrakPluginPackage(typeof(MyEffects))]`, `MyEffects : IIdrakPluginPackage`) and load it with `-P`:
`idrak -P my-effects.dll data synth text.txt -o pages.jsonl --fonts DIR --scan cafe --scan mixed`.

## Fonts written

`FontWriters` writes any face (`IFontFace`, whatever read it) as a font file; the built-in writer is "truetype"
(`TrueTypeWriter`, `.ttf`), the format Idrak works from. WOFF, read and written, comes from the `Idrak.Imaging.Plugins`
package, a plug-in on the same registries.

```csharp
IFontFace face = FontFormats.Read("fonts/sans.otf")[0];                   // TrueType or CFF outlines
FontWriters.Save(face, "out/sans.ttf");                                    // whole, with its layout tables
FontWriters.Save(face, "out/sans-subset.ttf", new FontWriteOptions { Glyphs = [0, 36, 37, 38, 39] });
```

- **Whole or a subset:** `FontWriteOptions.Glyphs` keeps those glyphs and the parts of composite glyphs, with
  `KeepLayout` (on by default) every glyph the substitutions reach, and keeps the glyph ids (the others written empty),
  so text already placed by glyph id draws the same; without `KeepLayout` the layout tables are left out (what a PDF
  embedding needs). Cubic outlines become quadratic within `CurveTolerance` font units (1 unless
  `IDRAK_FONT_CURVE_TOLERANCE` sets it); hinting is kept only for a whole face with `KeepHinting`; `Names` replaces name
  strings, the face's own (its copyright and licence) kept. The same face and options write the same bytes. The PDF
  writer embeds its subsets through this writer.
- **Not written:** OpenType with CFF outlines, WOFF2, a variable font's variations (its default instance is written),
  and the `BASE`, `JSTF` and `MATH` tables (`kern` is, with `KeepLayout`).
- **Legacy fonts converted once:** a face a font map makes complete (`FontMaps`: a legacy layout's characters, the glyphs
  drawn for what it lacks, its ligatures and pairs as layout tables) is written once as a TrueType font and kept by
  `FontCache` in a folder (`IDRAK_FONT_CACHE`; default `fonts` under the cache folder; `0`, `off`, `false` or `no`: not
  kept, mapped and drawn at every read; `--font-maps cache=on|off|DIR` in the `idrak` tool), named by a hash of the
  font, its map and the drawing settings, written only where the drive has room. `FontFormats.Read` then opens it as a
  plain TrueType face: a few milliseconds instead of mapping and drawing again, and the same outlines and pages either way.

## A sheet to write a font on

`GlyphSheet` draws a blank sheet with a cell for each character of a list, to print and write on by hand: faint guides
(baseline, x-height, ascender, descender), a small label of what to write, the thicker ends of the baseline where a joined
form's stroke runs on, a faint letter under each mark so its place is known, four corner marks, a dot at every cell's
corner, and a machine-readable page mark. The mark holds the sheet's layout, the page's number and the character sets it
asks for (51 bytes, up to 12 damaged bytes mended), so filled pages are read back in any order and any way up without
being told what is on them; the glyph source "sheet" (Idrak.Vision) reads them.

```csharp
var sheet = new GlyphSheet(CharacterList.Parse("latin-letters*2,latin-digits*3,punctuation"));
IFontFace[] labels = [FontFormats.Read("fonts/sans.ttf")[0]];
for (int page = 0; page < sheet.PageCount; page++) ImageEncoders.Save($"out/sheet-{page + 1}.png", sheet.Draw(page, labels, 300));
sheet.Write(document.AddPage(sheet.PageSize.Width, sheet.PageSize.Height), 0, labels);   // a page as vectors, its labels real text
```

- **What to write is data.** `CharacterSets` holds the sets by name: `latin-digits`, `arabic-indic-digits`,
  `extended-arabic-indic-digits`, `latin-letters`, `arabic-letters` (every joining form, and the lam-alef ligatures),
  `arabic-marks` (each vowel mark, and the shadda with each), `punctuation` and `arabic-punctuation`; then signs, spaces,
  further letters and marks, and sets made of others (`latin`, `arabic`, `symbols`, up to `all`;
  `CharacterSets.Describe()` lists them); each is a JSON file among this package's resources, and nothing in the code
  names a script. A set of your own is a JSON file in the same form (characters or ranges, other sets by name, forms with
  their labels and joins, notes, the carrier drawn under marks) or plain text (every different character of it), read by
  `CharacterSet.Read` and registered with `CharacterSets.Register`.
- **A list** is one text wherever characters are asked for (a sheet, a font to complete, the `idrak data` commands):
  `latin-letters*2,latin-1,-currency,U+2022,U+2190..U+2193` names sets, characters and ranges, `*N` asks for each N
  times, and `-` takes away what is written with those characters. `CharacterList.Parse` reads it; `CodePoints` is what a
  font needs for it, `CharacterSet.LackedBy` what a font lacks. Characters that leave no ink (spaces, joiners) have no
  cell on a sheet.
- **Settings** (`GlyphSheetOptions`): the page (A4, Letter, A5 or a size in millimetres), margin, cell, writing size,
  label strip, the guides' heights, darkness and thickness, the title and the instructions. The frame is at most 186 x
  253 mm, so a sheet made for A4 prints on Letter at its own size too.
- `PerspectiveWarp` is the shared helper that straightens a page (and that the "perspective" and "desk" transforms use):
  a homography from four corners or fitted to many points, and planes warped by any map of rows.

## Fonts completed

`FontCompleters.Complete` gives any face (read from a file, mapped, made from a sheet, embedded in a document with a
handful of glyphs and no tables) the characters it lacks, in its own look, and says of every one how it came to be there:

```csharp
IFontFace face = FontFormats.Read("fonts/hand.ttf")[0];
FontCompletion made = FontCompleters.Complete(face, new FontCompletionOptions("latin,arabic,-currency,U+2022")
{
    Donors = FontFormats.Read("fonts/sans.ttf"),                           // none needed
});
foreach (CompletedCharacter c in made.Characters.Where(c => c.Way == FontCompletionWay.LeftOut))
{
    Console.WriteLine(c);                                                  // never left out, or drawn, without saying so
}

FontWriters.Save(made.Face, "out/hand-whole.ttf");
ImageEncoders.Save("out/hand-whole.png", FontProof.Draw(made));            // look at it
```

- **How a glyph is made** by the built-in completer, "matched", in this order, each way a setting that turns it off:
  *found* (its name, a symbol font's code, a form's own character, a character that looks the same), *composed* from the
  font's glyphs (a letter and its marks by Unicode's decomposition, a letter on the shape and with the dots of one like it,
  fractions, turned and mirrored signs), *taken* from a donor and restyled (heights, pen, slant, spacing), or *drawn* from
  strokes. What the font looks like is measured from its own ink. How characters are made is data
  (`completion-glyphs.json`, drawn for Idrak; `data=FILE` reads yours over it), as are the character sets
  (`character-sets/*.json`, `CharacterSets`): no code names a script.
- **Layout:** each joining form gets its substitution, each required ligature its rule, and each mark a place on every
  letter, in every form and on ligatures, and over other marks. A font whose marks have no places, or places on some
  letters only, is given the missing ones. What the font has (glyphs, advances, rules, places) is not changed.
- **Refused:** a font (or donor) whose licence bits (OS/2 `fsType`) forbid changing it, unless `rights=on` says you have
  the right.
- **Weight:** the pen is read from any letters the font has, though it be one: small ones, capitals, digits, another
  script's; from the weight the font says it has when there is nothing to read.
- **Settings:** `FontCompletionOptions.Settings`, or `IDRAK_FONT_COMPLETION` (`pen=1.1,ends=round`). The same font,
  characters and settings make the same bytes on any number of threads.
- **Text set with fonts** (`TextLayout`, `DocumentTextSetters`, a PDF form's fields, `PageLayouts`): a letter any of the
  fonts given has comes first; one none has is made to look like the font with the most of the text (the first of
  equals), and only those the text needs (`FontCompleters.ForText`). Text that lacks nothing is set as before, and no
  completer is asked. Where every font's licence forbids changing it, they keep their letters and what they lack is
  in plain letters of Idrak's own, as heavy and leaning as the first of them. What was made is said (`TextBlock.Made`,
  `RenderedPage.Made`, `IDocumentEditor.Issues`, `IDocumentBuilder.Issues`; `Unmatched` for the plain ones), and so is why. `FontCompletion` "off" on their options, or
  `IDRAK_FONT_COMPLETION=off`, makes none.
- **Elsewhere:** `SyntheticPageOptions.Completion` completes the fonts of training pages with whole sets before the first
  page, and the font maker's `complete` option what a sheet lacks; both are off unless set. Another completer registers in `FontCompleters` and is
  checked by `Conformance.CheckFontCompleter`.

## What pages are like

`PageMeasurer.Measure` reads images, documents and folders of them and gathers what every registered measure
(`PageMeasures`) says of their pages into `PageStatistics`, a JSON file of numbers and font names (no text, no picture, no
file's name):

```csharp
PageStatistics letters = PageMeasurer.Measure(["letters/"]).Statistics;
letters.Write("letters.json");
double body = letters.Measure("fonts")!.Column("size")!.Quantile(0.5);      // the size the middle character is set at, in points
double scans = letters.Measure("page")!.Column("source")!.Share("scan");    // the share of the pages that are scans
PageSample page = letters.Pick(new Random(1));                              // one page as it was measured, every measure's rows
```

This package registers `page` (what a page is, its size), `fonts`, `characters`, `layout` (margins, columns, lines, spacing,
alignment, direction), `paragraphs` (a row each: where it stands, its lines and how far the last one runs, how it lies, its
size, weight and colour, and by which cuts its part of the page stands apart from the others) and `letters` (an image's
letters: height, stroke, slant, width, and the nearest of the fonts in `letters.fonts`). `PageStatisticsComparison.Of(one, other)` holds two statistics against each other, a number from 0 (the
same) to 1 a column, a measure and over all; `SyntheticPageOptions.Like` (Idrak.Text) draws pages like the measured ones, in
the font `FontLikeness.Choose` finds nearest to the one they name.

A measure is a table: `IPageMeasure.Columns` (numbers with a unit and a step, or words) and the weighted rows it adds for
each page (`fonts`: a row for each font, size and colour, weighted by its characters). What it cannot measure it says is
unknown, and why; a page is never given a default. Pages kept whole (`PageStatistics.Samples`) hold every measure's rows of
the same page, each with the number of pages it stands for; they come from every kind of page, told apart by the words of
the columns that split them, so a rare kind stays. In a measure of your own:

1. implement `IPageMeasure`: the columns, what it reads (`PageMeasureReads.Content`, `Images` or `Pixels`), and
   `Measure(page, settings, rows)`, reading `page.Content` (the document's runs, paths and images), `page.Pixels` or
   `page.Grey`; what another measure needs too goes through `page.Shared`, worked out once a page;
2. write in `Set(rows, like)` the settings that draw such a page (`like.Page("size", 28)`, `like.Scan("rotate=0.4")`,
   `like.Shape("box")`, `like.Font(...)`, `like.Paragraph(...)` for a place its text stands in), and name them in `Sets`; say with `like.Leave("pictures")` what the page has that none
   draws;
3. register it with `PageMeasures.Register`; every run then measures it, `idrak data measure` too, and
   `Conformance.CheckPageMeasure` checks it (Idrak.Abstraction.Testing). One that needs something to be given first (a model)
   says so in `Runs(settings)`: without it a run leaves the measure out unless it is asked for by name.

**The shapes on a page.** The measure `shapes` has a row for each: its kind, its place and size (shares of the page), its
line's width (thousandths of the page's width) and kind, its colours, its turn, whether it is filled, a grid's rows and
columns, how many lines of text stand in it, and whether it stands at the same place on the document's other pages. The
measure `shape-counts` has a row for each page and a column for each kind: the share of pages with one is the chance to draw
one.

- **From a document** the shapes are exact: lines, rules, underlines, boxes, grids, circles, ellipses, polygons, curves,
  fills, rows of bars, pictures and watermarks, however they were drawn (a table of thin fills, a frame of two outlines).
  Headers, footers and page numbers are what repeats on a few pages spread over the document; a page alone does not say,
  and they are unknown.
- **From a scan or an image** the same kinds, as far as the pixels tell; what they do not is unknown (polygons, curves,
  what repeats).
- **`found` says how sure a row is:** `drawn` (the document draws it), `seen` (measured on the pixels) or `likely`. An
  `emblem`, a `stamp` and a `signature` are always likely: they are told by their look and place alone, never by what they
  stand for. An emblem is compact, at the page's head and clear of its edge; a stamp has a rim, or is one coloured ink over
  text or in many pieces round a drawing; a signature is a pen's long thin line away from the running text, taller than it or
  in a colour the page is not printed in. What stands in a stamp is a part of it.
- **A watermark's row** says what it shows (`shows`: a picture or words), whether it lies over the text (`over`), as large as
  what is seen of it (a picture's empty edges are none), how dark it looks on the mean, and its hue as it is at its full
  strength, since a pale colour is near white whatever it is (`several` for more than one). A grid that is filled in part names
  its cells (`filled-cells`: `R1`, `C2`, `3.4`), and a filling says how strong its colour is (`fill-saturation`).
- **A picture's row,** and an emblem's, says its two main colours (`ink` and `colour` the one most of it has, `fill` and
  `fill-colour` the next) and how much of its box is covered (`cover`). `shows` is `code` for a square machine-read code, found by
  its three finders; a code of bars is `bars`. On an image an area of many colours is a picture, and what runs out from the page's
  corner is one shape.
- **Drawn again:** `Set` writes each shape as a step of the layout `shapes` at its place, in its colours, a stamp or a signature
  as one of the library's own designs, a picture, an emblem and a watermark as the user's own, else a neutral one in its main
  colours, a code as one of made-up digits. Free curves and joined cells are measured and have no step yet.
- **Settings** (`idrak data measure --set shapes.KEY=VALUE`, the same keys for `shape-counts`): `least`, `line-least`,
  `line-most`, `join`, `align`, `rule`, `grey`, `pale`, `watermark`, `band`, `repeat-pages`, `repeat-share`, `mark-least`,
  `mark-most`, `head`, `foot`, `pixels-least` (an image smaller than this, 400 pixels, says nothing of its shapes: they are
  unknown) and `likely` (`off`: no kind told by its look alone). Lengths are shares of the page's width.

**How a scan looks.** The measure `look` tells it from the pixels of scans and image files: one row a page, a column for each
effect the scan steps draw, named as the image transform and in the unit of its setting. What it measures draws the same
look again:

```csharp
MeasuredRows look = PageMeasurer.Measure(PageMeasurer.Page(ImageCodecs.Decode("scan.jpg")), "look");
double turned = look.Value(0, "rotate").Or(0);                              // degrees; .IsUnknown and .Why where it cannot be told
```

- **Letters:** `rotate`, `perspective`, `blur` (pixels), `fade` and `uneven`, `glyph-ink`, `dropout`; `stroke` is how heavy
  they are. Told from the lines and from thousands of cuts across straight strokes, so they need text, in any script.
- **Paper:** `paper-red`, `paper-green`, `paper-blue`, `light`, `vignette`, `shadow`, `wrinkle`, `fold`, `streak`, `speckle` with
  `speck-size`, `bleed`, `holes`, `cutoff` and `tear` with their `fill`, `highlight`.
- **File:** `colours` (colour, grey, black-white), `noise` before the JPEG, `jpeg` (its table's quality, or told from the pixels
  where the file no longer says it), `misregister`.
- **0 and unknown:** 0 is looked for and not there; where something is seen that may be the effect or not, or a page is too
  bare, thin, blurred or dark to tell, the value is unknown, and says why. What no pixel tells for sure (tape, pen marks,
  stains, scratches and the like) is unknown on every page, in `others`.
- **No row:** a page drawn by software, one whose writing is painted over a picture, a picture or a cover (hardly any even
  ground, or no lines of letters: `look.ground`, `look.letters`), a page whose writing runs up or down. The reason is given.
- **Asked for much evidence,** as other things look like them: `bleed` and `wrinkle` are unknown on paper with a watermark or
  another pale print, `light` and `vignette` on paper of more than one tone, `noise` where its grain is in some places only,
  `perspective` unless the lines' turn changes evenly down the page, `uneven` where inks of two darknesses stand on the page,
  a weak `dropout`, `highlight` only for a strong colour over letters. A weak effect is missed rather than made up.
- **Photos:** what lies round the paper is not measured as paper; `cutoff` and `tear` are unknown where it is no straight strip.
- **Settings** (`IDRAK_PAGE_MEASURES`, `--set`): `look.least-NAME` is the least an effect is said to be there at;
  `look.turn=20` looks for wider turns; `look.speck`, `look.line`, `look.crease` and `look.faint` are how dark a mark must be;
  `look.hue`, `look.unlike`, `look.alike`, `look.together` and `look.marker` are the evidence asked for (paper of one colour, a
  grain all over it, specks that lie apart, a marker's strong colour).
- **Its time:** it reads the pixels of every scan, which takes most of a run's time over scans: `--sample` measures fewer pages,
  and `--measures` only the measures named.

## Documents

**Pages drawn to pixels.** The page drawer "coverage" (registered in `DocumentPageDrawers`, used by
`IDocument.DrawPage` and `DocumentPageDrawers.DrawPages`) draws any `DocumentPage`, a scan's image or a vector page,
whatever format read it: fills by their rule, strokes through `Pens` with their caps, joins and dashes, glyph runs
through their faces' outlines, images placed by their matrix with their masks, clips, shadings, tiling patterns,
transparency groups, soft masks and the sixteen blend modes, and each annotation's appearance as a viewer shows it (its
flags honoured). A page with parts that blend is a group of its own laid over the paper (ISO 32000-2, 11.4.7), so a
screened part over nothing keeps its colour. A page is drawn band by band, the bands spread over the cores, so a large page at a high resolution
holds one band of working memory a core.

A font the document does not embed, or whose program cannot be read, is stood in for from the places
`DocumentDrawOptions.FontSources` names (`DocumentFontSources`; `IDRAK_DOCUMENT_FONT_SOURCES`), each asked in turn for
the characters those before it could not give; an app registers its own place, and a name left out turns that one off.
The font itself is looked for in every place first, then one like it:

1. "document": the same font embedded elsewhere in the document (another page's, another subset of it), else one of its
   family and style. Only characters whose shape is certain are taken: as wide as the document says they are, and named
   by the program's own character map (or, where it has none, by a document whose widths agree throughout); never a
   letter that joins, whose shape its place decides. The document's other fonts are looked at only when a font is
   missing, once a document.
2. "completed": that font, with the characters it lacks made to look like it by a font completer (`FontCompleters`,
   `DocumentDrawOptions.FontCompleter`; see "Fonts completed"), in memory and only those its pages show, once a document.
   The issue says how many characters were made, not found, and names them. A letter that joins is not made, and a font
   whose licence bits forbid changing it is used as it is: the reason is an issue, and the next place is asked.
3. "folders": the font itself, by its name and style, in the folder given, `DocumentDrawOptions.Fonts`
   (`IDRAK_DOCUMENT_FONTS`), as a font matcher finds it (`DocumentFontMatchers`, "likeness" built in,
   `DocumentDrawOptions.FontMatcher`).
4. "machine": the font itself among the machine's own, the same way, only when asked (`MachineFonts`).
5. "completed-like": whichever font stands in, completed the same way, so that a word is of one font and has no gap: the
   font itself where a folder or the machine has it, else the first of the places below that has half of the characters
   the page shows in it (the most like it, though it have none, when no place has any). A letter its family has in the
   document is taken from there and made to match; the others are drawn. Named after the places below instead, a real
   letter of the next font comes before a made one. `FontCompletion` "off" (`IDRAK_FONT_COMPLETION=off`) makes none.
6. "document-family": another style of its family the document embeds, for the characters that font's own program names.
7. "folders-like": what the matcher finds most like it in the folder: its family, else a font made to its widths, else
   the one most like it (fixed pitch, serifs, weight, slant) that has its characters.
8. "document-like": any other font the document embeds, the most like it first, for the characters its program names.
9. "machine-like": what the matcher finds most like it among the machine's own, only when asked.
10. "plain": for a character no place has, when there is no font to complete either: a plain letter of Idrak's own, drawn
    from strokes alone. Its weight is the one the document states or the font's name says, it leans where the document
    says so, and it is as wide as the document's own; Arabic is joined, its marks in place. The issue counts and names
    each as made without a font to match. A glyph the document gives no character for is never guessed.

An embedded font whose glyphs are not the letters its codes say (an old font that keeps another script's letters at them, a
subset numbered from "A") stands in for no letter: its letters are compared with letters. Letters that join and that no
font has are made last of all, and joined.

The very font the document names draws its glyph ids as they are; any other draws its characters, letters that join
shaped across the glyphs and runs they were stored in, each glyph fitted to the document's width (a dot or a dash never
widened), slanted and emboldened as the name asks; where joined letters stand in places wider than they are, the font's
own joining stroke runs on between them. Each stand-in is counted as `substituted-font`, with the place each
face is from and why it was chosen, and what nothing can draw is left out and counted as `missing-font`. An embedded font
that can be read is drawn as the file has it, its sign for a missing glyph included. The drawer's settings are
`DocumentDrawOptions`, each refused out of its range naming itself:

| Setting | Variable | Default | What it sets |
|---|---|---|---|
| `Dpi` (or `PixelsPerPoint`) | `IDRAK_DOCUMENT_DPI` | 150 | The resolution |
| `Colour`, `Background`, `Hidden` | | RGB, white, false | Grey or RGB pixels, the paper, whether a scan's hidden text is drawn |
| `Parts`, `Printed` | `IDRAK_DOCUMENT_ANNOTATIONS` (screen, print, off) | text, images, paths and annotations; false | What is drawn, and whether annotations are drawn as printed |
| `Fonts` | `IDRAK_DOCUMENT_FONTS` | none | A folder of fonts for text whose font is not embedded or cannot be read |
| `MachineFonts` | `IDRAK_DOCUMENT_MACHINE_FONTS` | off | Whether this machine's fonts stand in too, after `Fonts` (off: a page is drawn the same everywhere) |
| `FontSources` | `IDRAK_DOCUMENT_FONT_SOURCES` | the order above | Where a face for such text is looked for, in order; a name left out turns that place off ("none": all) |
| `FontCompleter`, `FontCompletion` | `IDRAK_FONT_COMPLETION` (the settings) | "matched", its defaults | What makes the characters a font that stands in lacks, by name, and its settings, `KEY=VALUE,...` ("off": none is made) |
| `FontMatcher` | | "likeness" | What finds the stand-in in a folder, by name |
| `BandPixels` | `IDRAK_DOCUMENT_BAND_PIXELS` | 131,072 | About how many pixels a band holds (1 to 67,108,864); `MinBandRows` 8 and `MaxBandRows` 1,024 bound its rows |
| `ShadingSteps` | `IDRAK_DOCUMENT_SHADING_STEPS` | 1,024 | The table axial and radial shadings are drawn through (2 to 1,048,576) |
| `MaxTilePixels` | `IDRAK_DOCUMENT_MAX_TILE_PIXELS` | 1,048,576 | The largest tile a tiling pattern is drawn into (1 to 67,108,864) |
| `FillFlatness` | `IDRAK_DOCUMENT_FILL_FLATNESS` | 1/32 pixel | How closely fills, glyphs and clips follow their curves (0.001 to 16) |
| `StrokeFlatness` | `IDRAK_DOCUMENT_STROKE_FLATNESS` | 0.1 pixel | How closely strokes and their round joins, caps and dots follow their curves (0.001 to 16) |
| `WholePixels` | `IDRAK_DOCUMENT_WHOLE_PIXELS` | on | Whether upright rectangles, thin strokes, clips and images are put on whole pixels, as viewers do: a table's rules are dark lines, a scan's strips meet (off: each covers exactly its part of a pixel) |
| `MaxSmoothMagnification` | `IDRAK_DOCUMENT_SMOOTH_MAGNIFICATION` | 2.8 | How many times its size an image may be magnified and still be read between its pixels (1 to 1,000,000); more, it is drawn as blocks, unless its document asks for it to be smooth (`DocumentImage.Interpolate`) |
| `DocumentInks.Used` (for the whole process) | `IDRAK_DOCUMENT_INKS` | "press" | How colours given in ink (CMYK) with no profile are shown, images' too: as a press lays inks on white paper and viewers show them, or "plain", each ink a pure screen colour; an app registers its own with `DocumentInks.Register` |
| `MinSubstituteStretch`, `MaxSubstituteStretch`, `SubstituteSlant`, `SubstituteStroke` | | 0.75, 4/3, 0.21, 0.03 | How a face found for a font that is not embedded is fitted: stretched to the widths, slanted for an italic, stroked for a bold (an app's choice of look, in code) |
| `Drawer`, `Rasterizer`, `Pen` | | "coverage", "coverage", "ideal" | The pieces it draws with, by name, each replaceable |

The drawer's rasterizer fills outlines by the nonzero or even-odd rule (`IOutlineRasterizer.Fill` with an `OutlineFill`;
glyphs keep their own rule, unchanged) and draws the same pixels whatever the bands. The drawing's `Issues` say what
stood in (`substituted-font`) and what was left out (`missing-font`, `not-drawn`), never thrown; a page drawn from its
document (`DrawPage`) also gives what reading it reported (a damaged part, an image no codec reads), each once.

**Text set for a document.** The text setter "shaped" (`DocumentTextSetters`) sets text into lines of placed glyphs:
each paragraph through the Unicode bidirectional algorithm, cut into runs of one script and direction, each shaped by
its script's shaper in the first face that has its characters, lines broken at spaces within a width. The PDF writer
lays a form field's value out with it, so a field fills right in every script; an app writing text sets it the same way
(Idrak.Data's README shows a page written with it). Nothing in it is for one language or script.

**Colours, marks and pictures on a page.** A step of a shape profile has a colour of its own with `color=RRGGBB`; a
`ShapePlan`'s paths, areas and texts carry it (`Colour`; null: the page's ink), and `ShapePlan.Pictures` places pictures: a box,
a turn, how dark, and the source that draws them, of `PagePictures`: `files` (a picture given, or one of a folder's, by the seed)
`mark` (a neutral mark of the library's own shapes and letters), `emblem` (a small emblem in one or two colours, partly filled) and
`made` (a neutral picture, or a decoration of the page's edge), or an app's `IPagePicture`
(`Conformance.CheckPagePicture` checks one). The shape `picture` places one as it is (`picture=emblem` an emblem; the page settings
`pictures` and `emblem-pictures` give the user's own), and `bleed=on` carries what reaches the edge of the page's shapes on to the
paper's. The shape `code` draws a Code 128 or a QR code of digits as its standard says. The shape `watermark` uses both: `watermark=picture`, `mark` or `words`, with
`tone`, `turn`, `tiles=7x4` and `over=on`; the page settings `watermark` (a chance) and `watermark-shapes` put one on a page
of any built-in layout. On a page that has any of this, the shapes are drawn on its ground in their order, its text above them,
and a mark that lies over the text last, showing the text through, so nothing hides a word; a page that has none is drawn
as it always was. `PageBlock.Name` says what each drawing is (`as=NAME` on its step, else its shape). A block's box is that of its
ink; `Place` is the place a text was set in, and `Parts` what is in it: each paragraph or drawing called by what it is
(`PageParts`) with its ink line by line (`PartInk`, points round it, which `ImageTransformPipeline.Apply(image, points)` moves as a
look moves the page). `IPageLayout.Split` says what of a text one page holds. A vector page writes
the same: pictures as images with their masks (`IDocumentPageBuilder.Image` with a mask), marks over the text as part-clear ink.

**Pages of shapes written.** `DocumentShapes.Write(page, plan, style)` writes a `ShapePlan`'s pictures, areas and strokes, and
`DocumentShapes.Write(page, block, text, x, y, style)` a `TextBlock`'s lines (as `TextLayout` laid them out), through any `IDocumentPageBuilder`:
a synthetic page or a glyph sheet as vector paths and real, searchable text, not only as an image.
`DocumentShapes.Write(page, plan, style, lettering, pageText)` also writes the plan's texts (an emblem's name round its
ring, a stamp's word) as the page draws them: glyph by glyph turned onto the path where each stands
(`IDocumentPageBuilder.Glyphs` with a matrix a glyph), each with the characters it stands for. `DocumentShapeStyle.Left`
and `Top` put a page cut from a larger drawing at its corner. A page a built-in layout drew keeps what it was drawn from
when `PageStyle.Vectors` asks (`RenderedPage.Vectors`, an `IPageVectors`): its paper, rules, shapes, text blocks (posed
glyphs through their matrices) and ornaments, written whole (`Write`) or its own text alone as a hidden layer over the
page's image (`WriteText`); `idrak data synth --format pdf` and `pdf-vector` write them.

## Contracts

Every contract this package serves is shared, in Idrak.Abstraction (`ImageCodecs`, `ImageEncoders`, `ImageTransforms`,
`Augmentations`, `SampleSources`, `ImageData`, `CharacterSets`, `FontFormats`, `FontWriters`, `FontCache`, `OutlineRasterizers`,
`TextShapers`, `PageLayouts`, `PagePictures`, `ScanProfiles`, `DocumentPageDrawers`, `DocumentTextSetters`), and this package registers its built-ins into them.
