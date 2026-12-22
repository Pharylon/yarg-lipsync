using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;

namespace LipsyncBuilder;

/// <summary>
/// The trained network that turns the phoneme on each frame into mouth shape weights. It is table lookups, matrix
/// multiplies and ReLUs: a stack of residual blocks that each look a few frames to either side.
/// </summary>
internal sealed class MouthNetwork
{
    public const int OUTPUT_COUNT = 30;

    private const string WEIGHTS_MAGIC = "YLSW";
    private const int WEIGHTS_VERSION = 1;

    // The style the network is asked for: 0 Rock Band 1, 1 Rock Band 2, 2 Rock Band 3
    private const int ROCK_BAND_3_STYLE = 2;

    // Frames of silence put before and after the song. The blocks together see 62 frames to either side, so the
    // song's own frames never see past this margin.
    private const int MARGIN_FRAMES = 64;

    private static readonly int[] _blockDilations = { 1, 2, 4, 8, 16, 1, 2, 4, 8, 16 };

    private readonly int _width;
    private readonly float[][] _inputByPhoneme;
    private readonly Block[] _blocks;
    private readonly float[] _headWeights;
    private readonly float[] _headBias;

    private sealed class Block
    {
        public int Dilation;
        public float Gain;
        public float[] FirstWeights = Array.Empty<float>();
        public float[] FirstBias = Array.Empty<float>();
        public float[] SecondWeights = Array.Empty<float>();
        public float[] SecondBias = Array.Empty<float>();
    }

    private MouthNetwork(int width, Dictionary<string, float[]> tensors)
    {
        _width = width;
        _inputByPhoneme = BuildInputByPhoneme(width, tensors);
        _blocks = _blockDilations
            .Select((dilation, index) => new Block
            {
                Dilation = dilation,
                Gain = tensors[$"blocks.{index}.gain"][0],
                FirstWeights = tensors[$"blocks.{index}.first.linear.weight"],
                FirstBias = tensors[$"blocks.{index}.first.linear.bias"],
                SecondWeights = tensors[$"blocks.{index}.second.weight"],
                SecondBias = tensors[$"blocks.{index}.second.bias"],
            })
            .ToArray();
        _headWeights = tensors["head.weight"];
        _headBias = tensors["head.bias"];
        if (_headBias.Length != OUTPUT_COUNT)
        {
            throw new InvalidDataException("The built-in network does not have the expected outputs");
        }
    }

    public static MouthNetwork LoadBuiltIn()
    {
        using var reader = new BinaryReader(EmbeddedFiles.Open("mouth-network.weights"));
        if (Encoding.ASCII.GetString(reader.ReadBytes(4)) != WEIGHTS_MAGIC || reader.ReadUInt32() != WEIGHTS_VERSION)
        {
            throw new InvalidDataException("The built-in network is not in the expected format");
        }

        int width = (int) reader.ReadUInt32();
        int tensorCount = (int) reader.ReadUInt32();
        var tensors = new Dictionary<string, float[]>();
        for (int tensorIndex = 0; tensorIndex < tensorCount; tensorIndex++)
        {
            string name = Encoding.ASCII.GetString(reader.ReadBytes((int) reader.ReadUInt32()));
            int dimensionCount = (int) reader.ReadUInt32();
            int valueCount = 1;
            for (int dimension = 0; dimension < dimensionCount; dimension++)
            {
                valueCount *= (int) reader.ReadUInt32();
            }

            var values = new float[valueCount];
            reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(values.AsSpan()));
            if (!BitConverter.IsLittleEndian)
            {
                throw new PlatformNotSupportedException("Only little-endian machines are supported");
            }

            tensors[name] = values;
        }

        return new MouthNetwork(width, tensors);
    }

    // What the first block sees for a frame: the phoneme's row, the style's row and the row that stands in for the
    // audio, which this program does not use
    private static float[][] BuildInputByPhoneme(int width, Dictionary<string, float[]> tensors)
    {
        var noAudio = tensors["no_audio"];
        var phonemeRows = tensors["phoneme_embedding.weight"];
        var styleRows = tensors["style_embedding.weight"];
        var inputByPhoneme = new float[phonemeRows.Length / width][];
        for (int phoneme = 0; phoneme < inputByPhoneme.Length; phoneme++)
        {
            var input = new float[width];
            for (int index = 0; index < width; index++)
            {
                input[index] = noAudio[index] + phonemeRows[phoneme * width + index] +
                    styleRows[ROCK_BAND_3_STYLE * width + index];
            }

            inputByPhoneme[phoneme] = input;
        }

        return inputByPhoneme;
    }

    /// <returns>Weights 0-1, <see cref="OUTPUT_COUNT"/> per frame, frame after frame.</returns>
    public float[] PredictMouthWeights(byte[] phonemeByFrame)
    {
        int frameCount = phonemeByFrame.Length;
        int paddedFrameCount = frameCount + 2 * MARGIN_FRAMES;
        var activations = new float[paddedFrameCount * _width];
        for (int frame = 0; frame < paddedFrameCount; frame++)
        {
            int songFrame = frame - MARGIN_FRAMES;
            byte phoneme = songFrame >= 0 && songFrame < frameCount ? phonemeByFrame[songFrame] : Phonemes.SILENCE;
            _inputByPhoneme[phoneme].CopyTo(activations, frame * _width);
        }

        var rectified = new float[activations.Length];
        var hidden = new float[activations.Length];
        foreach (var block in _blocks)
        {
            RunBlock(block, activations, rectified, hidden, paddedFrameCount);
        }

        return RunHead(activations, frameCount);
    }

    // activations += gain * second(relu(first(relu(activations) at frames -dilation, 0, +dilation)))
    private void RunBlock(Block block, float[] activations, float[] rectified, float[] hidden, int frameCount)
    {
        int width = _width;
        for (int index = 0; index < activations.Length; index++)
        {
            rectified[index] = Math.Max(activations[index], 0f);
        }

        Parallel.For(0, frameCount, frame =>
        {
            var output = hidden.AsSpan(frame * width, width);
            block.FirstBias.CopyTo(output);
            for (int tap = 0; tap < 3; tap++)
            {
                int sourceFrame = frame + (tap - 1) * block.Dilation;
                if (sourceFrame < 0 || sourceFrame >= frameCount)
                {
                    continue;
                }

                // Each output's weights are three rows of `width` side by side, one per tap
                AddMatrixTimesVector(block.FirstWeights, 3 * width, tap * width,
                    rectified.AsSpan(sourceFrame * width, width), output);
            }

            for (int index = 0; index < width; index++)
            {
                output[index] = Math.Max(output[index], 0f);
            }
        });

        Parallel.For(0, frameCount, frame =>
        {
            Span<float> branch = stackalloc float[width];
            block.SecondBias.CopyTo(branch);
            AddMatrixTimesVector(block.SecondWeights, width, 0, hidden.AsSpan(frame * width, width), branch);
            var output = activations.AsSpan(frame * width, width);
            for (int index = 0; index < width; index++)
            {
                output[index] += block.Gain * branch[index];
            }
        });
    }

    private float[] RunHead(float[] activations, int frameCount)
    {
        int width = _width;
        var mouthWeights = new float[frameCount * OUTPUT_COUNT];
        Parallel.For(0, frameCount, frame =>
        {
            Span<float> rectified = stackalloc float[width];
            var source = activations.AsSpan((frame + MARGIN_FRAMES) * width, width);
            for (int index = 0; index < width; index++)
            {
                rectified[index] = Math.Max(source[index], 0f);
            }

            var output = mouthWeights.AsSpan(frame * OUTPUT_COUNT, OUTPUT_COUNT);
            _headBias.CopyTo(output);
            AddMatrixTimesVector(_headWeights, width, 0, rectified, output);
            for (int index = 0; index < OUTPUT_COUNT; index++)
            {
                output[index] = 1f / (1f + MathF.Exp(-output[index]));
            }
        });
        return mouthWeights;
    }

    // output[row] += the dot product of the vector and `vector.Length` weights of the matrix row, from columnOffset
    private static void AddMatrixTimesVector(float[] matrix, int rowLength, int columnOffset,
        ReadOnlySpan<float> vector, Span<float> output)
    {
        for (int row = 0; row < output.Length; row++)
        {
            output[row] += Dot(matrix.AsSpan(row * rowLength + columnOffset, vector.Length), vector);
        }
    }

    private static float Dot(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        var leftVectors = MemoryMarshal.Cast<float, Vector<float>>(left);
        var rightVectors = MemoryMarshal.Cast<float, Vector<float>>(right);
        var firstSum = Vector<float>.Zero;
        var secondSum = Vector<float>.Zero;
        int vectorIndex = 0;
        for (; vectorIndex + 1 < leftVectors.Length; vectorIndex += 2)
        {
            firstSum += leftVectors[vectorIndex] * rightVectors[vectorIndex];
            secondSum += leftVectors[vectorIndex + 1] * rightVectors[vectorIndex + 1];
        }

        if (vectorIndex < leftVectors.Length)
        {
            firstSum += leftVectors[vectorIndex] * rightVectors[vectorIndex];
        }

        float sum = Vector.Sum(firstSum + secondSum);
        for (int index = leftVectors.Length * Vector<float>.Count; index < left.Length; index++)
        {
            sum += left[index] * right[index];
        }

        return sum;
    }
}
