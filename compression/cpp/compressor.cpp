// Gradient compressor: threshold selection + per-bin INT8 quantization +
// residual error feedback, with a synthetic-gradient experiment.
//
// Build:  g++ -O2 -std=c++17 -o compressor compressor.cpp
// Run:    ./compressor              (alpha = 0.5, bin size = 16)
//         ./compressor 0.75 32      (alpha, bin size)
//         ./compressor --sweep      (the alpha and bin-size tables in the README)
//
// Packet size: C = 5K + 4B bytes (INT32 index + INT8 value per kept value,
// one FP32 scale per bin).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace std;

const int NUM_VECTORS = 127;
const int VECTOR_SIZE = 127;

struct CompressedPacket {
    int originalSize;
    int binSize;
    vector<int> indices;            // positions of kept values
    vector<int8_t> quantizedValues; // INT8 values
    vector<float> scales;           // one scale per bin
};

// U = G + R; keep |U_i| >= alpha * M_b; quantize kept values to INT8 with
// scale M_b / 127; residual R = U - reconstruction.
CompressedPacket compressGradient(const vector<float>& gradient, vector<float>& residual,
                                  int binSize, float alpha) {
    int n = gradient.size();
    CompressedPacket packet;
    packet.originalSize = n;
    packet.binSize = binSize;

    vector<float> corrected(n), reconstructed(n, 0.0f);
    for (int i = 0; i < n; i++) corrected[i] = gradient[i] + residual[i];

    int numBins = (n + binSize - 1) / binSize;
    packet.scales.assign(numBins, 1.0f);

    for (int start = 0; start < n; start += binSize) {
        int end = min(start + binSize, n);
        int bin = start / binSize;

        float maxValue = 0.0f;
        for (int i = start; i < end; i++) maxValue = max(maxValue, fabs(corrected[i]));
        if (maxValue == 0.0f) continue;  // nothing to send in an all-zero bin

        float scale = maxValue / 127.0f;
        packet.scales[bin] = scale;

        for (int i = start; i < end; i++) {
            if (fabs(corrected[i]) >= alpha * maxValue) {
                int q = (int)lround(corrected[i] / scale);
                q = max(-127, min(127, q));
                packet.indices.push_back(i);
                packet.quantizedValues.push_back((int8_t)q);
                reconstructed[i] = q * scale;
            }
        }
    }

    for (int i = 0; i < n; i++) residual[i] = corrected[i] - reconstructed[i];
    return packet;
}

// Rebuild a dense gradient; positions that were not sent stay zero.
vector<float> decompressGradient(const CompressedPacket& packet) {
    vector<float> out(packet.originalSize, 0.0f);
    for (size_t k = 0; k < packet.indices.size(); k++) {
        int index = packet.indices[k];
        out[index] = packet.quantizedValues[k] * packet.scales[index / packet.binSize];
    }
    return out;
}

size_t packetBytes(const CompressedPacket& p) {
    return p.indices.size() * (sizeof(int32_t) + sizeof(int8_t)) + p.scales.size() * sizeof(float);
}

struct Result {
    double selectionRate, compressedBytes, reduction, relativeL2;
};

// 127 random vectors of 127 values in [-1, 1], fixed seed, residual reset per vector.
Result runExperiment(float alpha, int binSize) {
    mt19937 generator(42);
    uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    double squaredError = 0, originalNorm = 0, originalBytes = 0, compressedBytes = 0;
    long selected = 0;

    for (int v = 0; v < NUM_VECTORS; v++) {
        vector<float> original(VECTOR_SIZE);
        for (float& x : original) x = distribution(generator);
        vector<float> residual(VECTOR_SIZE, 0.0f);

        CompressedPacket packet = compressGradient(original, residual, binSize, alpha);
        vector<float> reconstructed = decompressGradient(packet);

        for (int i = 0; i < VECTOR_SIZE; i++) {
            double e = original[i] - reconstructed[i];
            squaredError += e * e;
            originalNorm += (double)original[i] * original[i];
        }
        selected += packet.indices.size();
        originalBytes += VECTOR_SIZE * sizeof(float);
        compressedBytes += packetBytes(packet);
    }

    return {100.0 * selected / (NUM_VECTORS * VECTOR_SIZE), compressedBytes,
            100.0 * (1.0 - compressedBytes / originalBytes),
            100.0 * sqrt(squaredError / originalNorm)};
}

void printRow(float alpha, int binSize) {
    Result r = runExperiment(alpha, binSize);
    cout << setw(6) << alpha << setw(6) << binSize << setw(12) << r.selectionRate
         << setw(12) << (long)r.compressedBytes << setw(12) << r.reduction << setw(12)
         << r.relativeL2 << "\n";
}

int main(int argc, char** argv) {
    cout << fixed << setprecision(2);
    cout << "Synthetic gradients: " << NUM_VECTORS << " vectors x " << VECTOR_SIZE
         << " values, uniform [-1, 1], seed 42, original size "
         << NUM_VECTORS * VECTOR_SIZE * 4 << " bytes\n";
    cout << " alpha   bin  selected %   bytes      reduction %  rel. L2 %\n";

    if (argc > 1 && strcmp(argv[1], "--sweep") == 0) {
        for (float a : {0.10f, 0.25f, 0.50f, 0.75f, 0.90f}) printRow(a, 16);
        cout << "\n";
        for (int b : {4, 8, 16, 32, 64}) printRow(0.50f, b);
        return 0;
    }

    float alpha = argc > 1 ? atof(argv[1]) : 0.5f;
    int binSize = argc > 2 ? atoi(argv[2]) : 16;
    printRow(alpha, binSize);
    return 0;
}
