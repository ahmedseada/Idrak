// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices.Cpu;

/// <summary>The CPU operations whose vector width is measured (CpuLaneSite), one field each by its name in the machine's choices file.</summary>
internal static class CpuLaneSites
{
    public static readonly CpuLaneSite AdamStep = new("AdamStep");
    public static readonly CpuLaneSite AddBroadcastScalar = new("AddBroadcastScalar");
    public static readonly CpuLaneSite AddBroadcastScalarFloat64 = new("AddBroadcastScalar float64");
    public static readonly CpuLaneSite AddDropout = new("AddDropout");
    public static readonly CpuLaneSite AddRmsNormAffine = new("AddRmsNormAffine");
    public static readonly CpuLaneSite AddRowVector = new("AddRowVector");
    public static readonly CpuLaneSite Affine = new("Affine");
    public static readonly CpuLaneSite AffineFloat64 = new("Affine float64");
    public static readonly CpuLaneSite AttentionRows = new("AttentionRows");
    public static readonly CpuLaneSite AttentionSegmented = new("AttentionSegmented");
    public static readonly CpuLaneSite AttentionSegmentedBackward = new("AttentionSegmentedBackward");
    public static readonly CpuLaneSite AttentionSpans = new("AttentionSpans");
    public static readonly CpuLaneSite AttentionSpansBackward = new("AttentionSpansBackward");
    public static readonly CpuLaneSite AttentionTiledBackward = new("AttentionTiledBackward");
    public static readonly CpuLaneSite Axpy = new("Axpy");
    public static readonly CpuLaneSite AxpyFloat64 = new("Axpy float64");
    public static readonly CpuLaneSite BinaryAdd = new("Binary Add");
    public static readonly CpuLaneSite BinaryMaximum = new("Binary Maximum");
    public static readonly CpuLaneSite BinaryMinimum = new("Binary Minimum");
    public static readonly CpuLaneSite BinaryMul = new("Binary Mul");
    public static readonly CpuLaneSite BinarySub = new("Binary Sub");
    public static readonly CpuLaneSite BroadcastAxis = new("BroadcastAxis");
    public static readonly CpuLaneSite Clamp = new("Clamp");
    public static readonly CpuLaneSite ClampFloat64 = new("Clamp float64");
    public static readonly CpuLaneSite ClampBackward = new("ClampBackward");
    public static readonly CpuLaneSite ClampBackwardFloat64 = new("ClampBackward float64");
    public static readonly CpuLaneSite Copy2D = new("Copy2D");
    public static readonly CpuLaneSite Dropout = new("Dropout");
    public static readonly CpuLaneSite DropoutBackward = new("DropoutBackward");
    public static readonly CpuLaneSite ExtremumBackward = new("ExtremumBackward");
    public static readonly CpuLaneSite Fill = new("Fill");
    public static readonly CpuLaneSite FilterPatches = new("FilterPatches");
    public static readonly CpuLaneSite FilterProducts = new("FilterProducts");
    public static readonly CpuLaneSite FilterProductsInput = new("FilterProductsInput");
    public static readonly CpuLaneSite FusedAdamW = new("FusedAdamW");
    public static readonly CpuLaneSite GatedActivationGELU = new("GatedActivation GELU");
    public static readonly CpuLaneSite GatedActivationReLU = new("GatedActivation ReLU");
    public static readonly CpuLaneSite GatedActivationSiLU = new("GatedActivation SiLU");
    public static readonly CpuLaneSite GatedActivationTanhSigmoid = new("GatedActivation tanh-sigmoid");
    public static readonly CpuLaneSite GatedActivationBackward = new("GatedActivationBackward");
    public static readonly CpuLaneSite Gather = new("Gather");
    public static readonly CpuLaneSite GroupReduce = new("GroupReduce");
    public static readonly CpuLaneSite GroupScaleShift = new("GroupScaleShift");
    public static readonly CpuLaneSite GruCell = new("GruCell");
    public static readonly CpuLaneSite GruCellBackward = new("GruCellBackward");
    public static readonly CpuLaneSite InvSqrt = new("InvSqrt");
    public static readonly CpuLaneSite InvSqrtFloat64 = new("InvSqrt float64");
    public static readonly CpuLaneSite LayerNorm = new("LayerNorm");
    public static readonly CpuLaneSite LayerNormBackward = new("LayerNormBackward");
    public static readonly CpuLaneSite LayerNormBackwardColumns = new("LayerNormBackward columns");
    public static readonly CpuLaneSite LeakyRelu = new("LeakyRelu");
    public static readonly CpuLaneSite LeakyReluFloat64 = new("LeakyRelu float64");
    public static readonly CpuLaneSite LeakyReluBackward = new("LeakyReluBackward");
    public static readonly CpuLaneSite LeakyReluBackwardFloat64 = new("LeakyReluBackward float64");
    public static readonly CpuLaneSite LogSoftmax = new("LogSoftmax");
    public static readonly CpuLaneSite LogSoftmaxBackward = new("LogSoftmaxBackward");
    public static readonly CpuLaneSite LstmCell = new("LstmCell");
    public static readonly CpuLaneSite LstmCellBackward = new("LstmCellBackward");
    public static readonly CpuLaneSite MatMul = new("MatMul", 4096);
    public static readonly CpuLaneSite MatMulFloat64 = new("MatMul float64");
    public static readonly CpuLaneSite MatMulTypedB = new("MatMul typed B", 4096);
    public static readonly CpuLaneSite MulAdd = new("MulAdd");
    public static readonly CpuLaneSite MulAddFloat64 = new("MulAdd float64");
    public static readonly CpuLaneSite NormApply = new("NormApply");
    public static readonly CpuLaneSite NormBackward = new("NormBackward");
    public static readonly CpuLaneSite NormStats = new("NormStats");
    public static readonly CpuLaneSite Pow = new("Pow");
    public static readonly CpuLaneSite PowFloat64 = new("Pow float64");
    public static readonly CpuLaneSite PowBackward = new("PowBackward");
    public static readonly CpuLaneSite PowBackwardFloat64 = new("PowBackward float64");
    public static readonly CpuLaneSite ResizeNormalize = new("ResizeNormalize");
    public static readonly CpuLaneSite ResizeNormalizeBytes = new("ResizeNormalize bytes");
    public static readonly CpuLaneSite RmsNorm = new("RmsNorm");
    public static readonly CpuLaneSite RmsNormAffine = new("RmsNormAffine");
    public static readonly CpuLaneSite RmsNormBackward = new("RmsNormBackward");
    public static readonly CpuLaneSite RmsNormRope = new("RmsNormRope");
    public static readonly CpuLaneSite Rope = new("Rope");
    public static readonly CpuLaneSite ScaleMaskSoftmax = new("ScaleMaskSoftmax");
    public static readonly CpuLaneSite ScatterAdd = new("ScatterAdd");
    public static readonly CpuLaneSite SgdStep = new("SgdStep");
    public static readonly CpuLaneSite Softmax = new("Softmax");
    public static readonly CpuLaneSite SoftmaxBackward = new("SoftmaxBackward");
    public static readonly CpuLaneSite SoftmaxCrossEntropyRows = new("SoftmaxCrossEntropyRows");
    public static readonly CpuLaneSite StoredGradient = new("StoredGradient");
    public static readonly CpuLaneSite Sum = new("Sum");
    public static readonly CpuLaneSite SumFloat64 = new("Sum float64");
    public static readonly CpuLaneSite SumAxis = new("SumAxis");
    public static readonly CpuLaneSite SumSquares = new("SumSquares");
    public static readonly CpuLaneSite SumSquaresFloat64 = new("SumSquares float64");
    public static readonly CpuLaneSite UnaryAbs = new("Unary Abs");
    public static readonly CpuLaneSite UnaryCos = new("Unary Cos");
    public static readonly CpuLaneSite UnaryExp = new("Unary Exp");
    public static readonly CpuLaneSite UnaryGelu = new("Unary Gelu");
    public static readonly CpuLaneSite UnaryGeluErf = new("Unary GeluErf");
    public static readonly CpuLaneSite UnaryLog = new("Unary Log");
    public static readonly CpuLaneSite UnaryRelu = new("Unary Relu");
    public static readonly CpuLaneSite UnarySigmoid = new("Unary Sigmoid");
    public static readonly CpuLaneSite UnarySign = new("Unary Sign");
    public static readonly CpuLaneSite UnarySilu = new("Unary Silu");
    public static readonly CpuLaneSite UnarySin = new("Unary Sin");
    public static readonly CpuLaneSite UnarySqrt = new("Unary Sqrt");
    public static readonly CpuLaneSite UnarySquare = new("Unary Square");
    public static readonly CpuLaneSite UnaryTanh = new("Unary Tanh");
    public static readonly CpuLaneSite UnaryBackwardAbs = new("UnaryBackward Abs");
    public static readonly CpuLaneSite UnaryBackwardCos = new("UnaryBackward Cos");
    public static readonly CpuLaneSite UnaryBackwardExp = new("UnaryBackward Exp");
    public static readonly CpuLaneSite UnaryBackwardGelu = new("UnaryBackward Gelu");
    public static readonly CpuLaneSite UnaryBackwardGeluErf = new("UnaryBackward GeluErf");
    public static readonly CpuLaneSite UnaryBackwardLog = new("UnaryBackward Log");
    public static readonly CpuLaneSite UnaryBackwardRelu = new("UnaryBackward Relu");
    public static readonly CpuLaneSite UnaryBackwardSigmoid = new("UnaryBackward Sigmoid");
    public static readonly CpuLaneSite UnaryBackwardSign = new("UnaryBackward Sign");
    public static readonly CpuLaneSite UnaryBackwardSilu = new("UnaryBackward Silu");
    public static readonly CpuLaneSite UnaryBackwardSin = new("UnaryBackward Sin");
    public static readonly CpuLaneSite UnaryBackwardSqrt = new("UnaryBackward Sqrt");
    public static readonly CpuLaneSite UnaryBackwardSquare = new("UnaryBackward Square");
    public static readonly CpuLaneSite UnaryBackwardTanh = new("UnaryBackward Tanh");
    public static readonly CpuLaneSite WeightNorm = new("WeightNorm");
    public static readonly CpuLaneSite WeightNormBackward = new("WeightNormBackward");
    public static readonly CpuLaneSite Where = new("Where");
    public static readonly CpuLaneSite WhereFloat64 = new("Where float64");
    public static readonly CpuLaneSite WhereBackward = new("WhereBackward");
    public static readonly CpuLaneSite AttentionDecode = new("AttentionDecode");
    public static readonly CpuLaneSite AttentionDecodeMerge = new("AttentionDecodeMerge");
    public static readonly CpuLaneSite AttentionTiled = new("AttentionTiled");
    public static readonly CpuLaneSite AttentionTiles = new("AttentionTiled tiles");

    /// <summary>A prompt's attention form (rows or tiles: CpuBackend.CausalTiles), measured as a site's width is and kept here by its shape's classes.</summary>
    public static readonly CpuLaneSite AttentionForm = new("AttentionTiled form");
    public static readonly CpuLaneSite NormRopeHeads = new("NormRopeHeads");
    public static readonly CpuLaneSite BiasGelu = new("BiasGelu");
    public static readonly CpuLaneSite SumRows = new("SumRows");
    public static readonly CpuLaneSite SumColumns = new("SumColumns");

    /// <summary>The float64 element-wise operations by their operation's value ("Unary Exp float64" ...).</summary>
    public static readonly CpuLaneSite[] UnaryFloat64 = [.. Enum.GetValues<UnaryOp>().Select(op => new CpuLaneSite("Unary " + op + " float64"))],
        UnaryBackwardFloat64 = [.. Enum.GetValues<UnaryOp>().Select(op => new CpuLaneSite("UnaryBackward " + op + " float64"))],
        BinaryFloat64 = [.. Enum.GetValues<BinaryOp>().Select(op => new CpuLaneSite("Binary " + op + " float64"))];
}
