// A store to a formatted (`[format(...)]`) layered `RWTexture{1D,2D}Array` must lower to a
// formatted layered surface store on the CUDA target, like the non-array stores do. The
// CUDA C++ API has no formatted layered surface write, so the prelude's
// `surf{1D,2D}Layeredwrite_convert` emit inline PTX (`sust.p.a{1,2}d`); before that they
// were empty stubs, so NVRTC compiled the store to nothing and the PTX silently lost it.

//TEST:SIMPLE(filecheck=CHECK): -target cuda -entry computeMain -stage compute
//TEST:SIMPLE(filecheck=CHECK-PTX): -target ptx -entry computeMain -stage compute

[format("rgba8")]
RWTexture2DArray<float4> outputArray;

[format("rgba8")]
RWTexture1DArray<float4> outputArray1D;

[format("r16f")]
RWTexture1DArray<float> outputScalar1D;

[format("r16f")]
RWTexture1DArray<float2> outputVec2_1D;

[format("r16f")]
RWTexture2DArray<float> outputScalar2D;

[format("rgba16f")]
RWTexture2DArray<float2> outputVec2;

[format("rgba8")]
RWTexture2DArray<int4> outputInt4;

[format("rgba8")]
RWTexture2DArray<uint4> outputUint4;

[format("rgba8")]
RWTexture2D<float4> output2D;

[numthreads(1, 1, 1)]
void computeMain()
{
    outputArray[uint3(0, 0, 1)] = float4(0.25, 0.5, 0.75, 1.0);
    outputArray1D[uint2(0, 1)] = float4(0.25, 0.5, 0.75, 1.0);
    outputScalar1D[uint2(0, 1)] = 0.5;
    outputVec2_1D[uint2(0, 1)] = float2(0.25, 0.75);
    outputScalar2D[uint3(0, 0, 1)] = 0.5;
    outputVec2[uint3(0, 0, 1)] = float2(0.25, 0.75);
    outputInt4[uint3(0, 0, 1)] = int4(1, 2, 3, 4);
    outputUint4[uint3(0, 0, 1)] = uint4(1, 2, 3, 4);
    output2D[uint2(0, 0)] = float4(0.25, 0.5, 0.75, 1.0);
}

// Every formatted store above selects the converting (`_convert`) surface helper for its
// element type, and the converting writes do not byte-scale their x coordinate (`* 1`)
// because `sust.p` takes texel coordinates.
// CHECK: surf2DLayeredwrite_convert
// CHECK: surf1DLayeredwrite_convert
// CHECK: surf2Dwrite_convert

// Every converting helper must lower to a formatted (`sust.p`) store in the PTX; the
// layered ones must not be dropped by an empty stub. Each vector width is emitted by a
// separate specialization, so all six layered widths are covered.
// CHECK-PTX-DAG: sust.p.a2d.v4.b32
// CHECK-PTX-DAG: sust.p.a2d.v2.b32
// CHECK-PTX-DAG: sust.p.a2d.b32
// CHECK-PTX-DAG: sust.p.a1d.v4.b32
// CHECK-PTX-DAG: sust.p.a1d.v2.b32
// CHECK-PTX-DAG: sust.p.a1d.b32
// CHECK-PTX-DAG: sust.p.2d.v4.b32
