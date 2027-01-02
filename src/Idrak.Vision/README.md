# Idrak.Vision

Computer vision for Idrak (no dependencies beyond Idrak): region classification in batches (`RegionClassifier`, with
`ComponentProposer` for the regions), content framing for classifiers of single objects (`ContentFrame`, also as a
loader transform), per-channel image statistics for normalization (`ChannelStatistics`), and detection and segmentation
over any network (`ModelDetector` with the application's `DetectionDecoder`, `ModelSegmenter`), with the small defaults
they build on (foreground extraction, connected components, non-maximum suppression, segmentation metrics).

Training detectors and segmenters: box losses (IoU, GIoU, DIoU, CIoU as one fused operation each way; L1 and smooth L1),
the sigmoid focal loss and soft dice (`DetectionLosses`, `SegmentationLosses`, by name in `VisionLosses`); matching
predictions to objects by IoU thresholds, by each object's best few candidates, by score and overlap together, or one to one
by the Hungarian algorithm (`BoxMatching`, `BoxMatchers`), on a head's anchors or its predictions (`DetectionObjective`,
by score and overlap unless its options name another); COCO and Pascal VOC mean average precision and mean IoU
(`CocoAveragePrecision`, `VocAveragePrecision`, `SegmentationMetrics`, by name in `VisionMetrics`); augmentations that move
boxes and masks with the pixels (resized crop, rotation, affine, colour jitter, cutout, mosaic, mixup, resize;
Idrak.Imaging's flip and shift; by name in `Augmentations`), and `AugmentedImageLoader`, which batches augmented samples on
worker threads while the model trains.

## Layers

`VisionTransformerEncoder`: the vision transformer tower SigLIP, CLIP and towers trained from scratch share, built
from a checkpoint's tensors under transformers' names (`FromTensors` with a prefix; the projections kept bfloat16 when the
checkpoint stores them so, `EncoderWeights`), written back under them (`Tensors`, `Load`, `Expected`), each layer
checkpointed while a trainer's `ActivationMemory.CheckpointBlocks()` scope is on (`ForwardTraining`); its shape is a
`VisionTransformerConfig`, every value a setting. `PatchGrid.AveragePool` pools the patch grid a projector reads. The
Gemma 3 (`Idrak.Vision.Plugins`) and IdrakVision plug-ins build their towers from it.

## Glyphs of handwriting

`GlyphSources` (Idrak.Abstraction.Data) names what finds labelled glyphs in an image, for a font made of them
(`OutlineTracers`, `FontMakers`; `idrak data font-from` runs the whole path). This package registers:

- **"sheet"**: a filled `GlyphSheet` (Idrak.Imaging) from a scan, a phone's photo or a drawn PDF page. The page is found
  whichever way up it lies, seen at an angle, mildly curled, dim or unevenly lit, and with one corner mark missing; its
  ink is straightened at the image's own scale. Each printed line is followed along the page and its place, width and tone
  measured where nothing is written on it, so it is taken out of the ink over it whether it came out pale (a scan, a
  phone's photo), dark, uneven and broken (a scanning app's filter) or as dark as ink (a hard black and white copy), and a
  stroke across or along it is neither cut nor thickened. Nobody has to say which kind of picture a page is. Each glyph
  keeps the sheet's baseline and size. Empty cells and cells filled over are left out by name, page, row and column;
  writing that touches the next cell's is cut from it; a glyph cut so, one that may still have print on it and one unlike
  the other copies of its character get a lower `Confidence` and say so in `Doubt`. `LabelledGlyph.Cell` and
  `FoundGlyphs.Set` tell the same cell read from two images. Its settings: `chars` and `chars-file` (what the sheet asks
  for, when its mark does not name it), `times`, `page`, `ink` (any, dark or coloured), `level`, `strong`, `speck`,
  `overlap`, `overfull`, `likeness`, `straightened`.
- **"cells"**: characters written apart (digits, printed letters, the entries of a table) on any page, with the page's
  text line by line. The page is made upright, ruled lines and borders are taken out, the lines are found by a
  registered line segmenter, and each line's ink pieces are matched with its characters in the order they stand on the
  page, whichever way each part of the text reads: a character's own pieces (dots, strokes, marks) are joined, ink that
  touches a neighbour's is left out. A page and each of its lines are kept only when the ink fits its own characters
  better than others in their places by more than chance, so a page given another page's text gives nothing. `reference`, a font of the script (or several
  between `|`), says what the characters look like; without one they are compared with their own copies on the page, and
  marks cannot be told from dots.
- **"words"**: joined writing, the same way, each word cut into its letters where the stroke between them is thinnest and
  both sides look most like the letters they should be; `reference` is required. Marks and dots go to the letter whose
  place for them they are nearest to. Its glyphs are not as good as a sheet's: with the same hand on a sheet and in joined
  lines, half of the sheet's outlines lie within 0.0014 of the size of what was drawn and all within 0.003, half of the
  words' within 0.006 to 0.008 and nine in ten within 0.014 to 0.03, now and then a letter is cut in the wrong place, and
  hands whose letters stand over each other lose up to half of their letters and marks. Use the sheet where the writer can
  fill one, and write each letter once by itself on a page of words too: the font shows a letter never written alone by
  one of its joined forms (`MadeFont.StandIns` names them).

The settings of both: `reference`, `lines` (projection), `ink`, `level`, `strong`, `speck`, `rulings` (on), `size` and
`slant` (auto), `agreement` (4.5: how sure it must be that the page holds its text, in standard deviations from chance;
pages of a dozen characters may need less), `line-agreement` (0.25: the share a line must reach of what its page leads
one to expect), `confidence` (0.5 for cells, 0.6 for words), `passes` (2: the second reading knows the page's own letters), `straightened`.

```csharp
var source = GlyphSources.Get("sheet");
FoundGlyphs found = source.Find(new GlyphSourceRequest(ImageCodecs.Decode("scan-1.jpg"), null, source.Read(new Dictionary<string, string>())));

var cells = GlyphSources.Get("cells");
var settings = cells.Read(new Dictionary<string, string> { ["reference"] = "source-sans-3.ttf" });
FoundGlyphs digits = cells.Find(new GlyphSourceRequest(ImageCodecs.Decode("table.png"), "14 256\n807 93", settings));
```

## Contracts

In `Idrak.Vision.Abstractions` (add the `using` line to name them): `IObjectDetector`, `ISegmenter`, `IRegionProposer`,
`DetectionDecoder`, `VisionLoss` and `VisionLosses`, `BoxMatcher` and `BoxMatchers`, `IVisionMetric` (`IDetectionMetric`,
`ISegmentationMetric`) and `VisionMetrics`, and the records they speak in (`Detection`, `SegmentationMask`,
`ForegroundImage`). Boxes (`BoundingBox`, `PixelBox`), training samples (`AnnotatedImage`), dataset annotations
(`AnnotatedDataset`, `ObjectAnnotation`, `ObjectMask`) and augmentations (`IAugmentation`, `Augmentations`) are in
`Idrak.Abstraction.Data`, which Idrak.Imaging and Idrak.Data use too.

`DetectionDecoders` (also in `Idrak.Vision.Abstractions`) holds the detection decoders by name: `ModelDetector` takes one
by name, and an image model family names its own. The library registers only the generic "boxes-scores" (a network that
already outputs boxes and class scores); a family's decoder (anchors, grids, box encodings) is registered by the plug-in
or app that brings the family.

## Lines of text on a page

`TextLineSegmenters` cuts a page into its lines, each with its place and its pixels, the page's tilt undone. Two are
registered, and a segmenter of your own goes beside them or in their place:

- `projection` (the one used unless another is named): rows with ink across the whole width. For pages of one column.
- `linked`: parts of ink linked beside each other, so every line is found by itself: the cells of a table, columns, the
  parts of a page's head and foot, light words on a dark bar (given as dark on light), smaller print, words up the side.
  What is tinted or pale behind the text does not matter, and a table's lines part its cells.

```csharp
var found = TextLineSegmenters.Segment(page, new LineSegmentationOptions { RightToLeft = true }, TextLineSegmenters.Linked);
foreach (var line in found.Lines) { Console.WriteLine($"{line.Index}: ({line.X}, {line.Y}) {line.Width} x {line.Height}{(line.Light ? ", light on dark" : "")}"); }
```

A small picture of a page, its letters under `SmallLetters` pixels high (13; 0: never), is enlarged first by `linked` until
they are `EnlargedLetters` high (17): points of a pixel or two are then told from noise. The lines are cut from the larger
picture, `PageLines.Enlarged` times as large; their boxes stay in the page's own pixels. A pen's stroke through two rows
leaves them two lines.

A page that lies on its side is laid upright by `linked` first (`Turns`, on unless it is switched off). The ink tells that it does;
which way up it stands, a reader tells that is asked how sure it is of a few lines upright and turned over. With a reader a page
upside down is laid upright too, and a block on its side on an upright page (a wide table, the head of a narrow column) is read in its
own direction. Without one a page on its side is turned clockwise and blocks stay. The boxes stay on the page as it is given;
`PageLines.QuarterTurns` says how the page was turned, `PageLine.QuarterTurns` how each line was laid level.

```csharp
var reader = model.LineReader();
var options = new LineSegmentationOptions { Sureness = reader.Sureness };
var found = TextLineSegmenters.Segment(page, options, TextLineSegmenters.Linked);
var texts = reader.Read([.. found.Lines.Select(l => l.Image)]);          // every picture is level, whichever way its words run
```

Words that are pale, small or beside a drawing are found better when the caller says where: `linked` looks at each of
`Regions` a second time by itself, for paler ink, and joins what it finds to the page's lines. Name only places known to hold
such words; over a whole head or foot it also reads what is no text.

```csharp
var options = new LineSegmentationOptions { Regions = [new LineRegion(80, 60, 300, 180) { ShortestKept = 1.6 }] };   // mostly a drawing: short pieces are left out
```

With a reader to ask (`Sureness`) each place is looked at in the ways that fit what stands there (`LineRegion.Kind`): paler, its colour by
itself (a blue stamp under black print), drawn words as one line (`Drawn`), the words along the round or oval frame of a stamp rolled out
straight (`Stamp`). Of all the lines found so those are taken that the reader is surest of; what the page's first look reads surely stays.
Every line in a place says which place it is (`Region`) and how sure the reader is of it (`Sureness`), and `Curved` marks the words of a
ring. In drawings much looks like words that is none: give a line under about 0.8 without its text.

```csharp
var options = new LineSegmentationOptions { Sureness = reader.Sureness, Regions = [new LineRegion(700, 1200, 260, 170) { Kind = LineRegionKind.Stamp }] };
```

Every other length in `LineSegmentationOptions` is relative to the letters or the page, so one setting holds for any resolution.
Words along a curve (the ring of a stamp) make no line, except in a place named as a stamp.

## Image models from their families

Image model families (classifiers, detectors, segmenters, backbones) are plug-ins: the `ImageModelFamilies` registry,
filled by whoever brings a family (the library registers none). `ImageModels.Load` reads a checkpoint (a safetensors
folder with config.json, or an ONNX file) through its family, and this package makes it ready for images with the
family's preprocessing:

```csharp
using Idrak.Vision;
using Idrak.Vision.Abstractions;   // ImageModelFamilies

ImageModelFamilies.Register(new MyDetectorFamily());          // a plug-in's family
DetectionDecoders.Register("my-grid", MyGridDecoder.Create);  // and its decoder
using var model = ImageModels.Load("models/my-detector");
var detections = model.Detector(new DetectorOptions { MinScore = 0.4f }).Detect(ImageCodecs.Decode("street.jpg"));
// model.Classifier().Build(), model.Segmenter(), model.Outputs().Build(), RegionClassifier.For(model)
```

## Areas a detector names on pages

The page measure `areas` runs a trained detector of yours over pages (`PageMeasurer`, `idrak data measure --detector
MODEL`): a row for each area with its class's name as the model gives it, its score, its place and its size. The model is a
folder or a file whose family is registered in `ImageModelFamilies`; without one a run leaves the measure out, and asked for
by name (`--measures areas`) it says the pages are unknown and draws none. Its settings (`--set areas.KEY=VALUE`): `model`, `score` (the least score, 0.25), `overlap` (areas over a better
one by more than this are left out, 0.5), `most` (areas a page, 300), `device` and `architecture`.

## Install

```bash
dotnet add package Idrak.Vision
```

## Example

```csharp
using Idrak.Vision;

// Single objects on a plain background (symbols, parts, cells, characters): regions found, framed, classified in batches.
using var classifier = RegionClassifier.Load("shapes.ikm").Build();   // a package from Predictor.Save
var found = classifier.Classify(ImageCodecs.Decode("board.png"), new ComponentProposer());
for (int i = 0; i < found.Count; i++) Console.WriteLine($"{found.Label(i)} at {found.Boxes[i]} ({found.Confidence(i):P0})");
```

Part of [Idrak](https://www.nuget.org/packages/Idrak), a self-contained deep-learning library for .NET.

## Documentation

Guides, samples and the full API overview: https://github.com/ahmedseada/Idrak

License: Apache 2.0.
