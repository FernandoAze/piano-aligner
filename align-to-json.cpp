/*
  Command-line tool for audio-to-score alignment with JSON output
  Usage: align-to-json <audio.wav> <score.solo> <score.meter> <output.json>
*/

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <sndfile.h>
#include <fftw3.h>

#include "AudioToScoreAligner.h"
#include "Score.h"
#include "Templates.h"

using namespace std;

const int SAMPLE_RATE = 44100;
const int BLOCK_SIZE = 1024 * 6;
const int HOP_SIZE = 128 * 6;

// Read WAV file and extract FFT features
vector<AudioToScoreAligner::DataSpectrum> extractFeaturesFromWAV(const string& wavFile) {
    vector<AudioToScoreAligner::DataSpectrum> features;
    
    SF_INFO sfInfo;
    memset(&sfInfo, 0, sizeof(sfInfo));
    
    SNDFILE* infile = sf_open(wavFile.c_str(), SFM_READ, &sfInfo);
    if (!infile) {
        cerr << "Error opening WAV file: " << sf_strerror(nullptr) << endl;
        return features;
    }
    
    cerr << "WAV file info:" << endl;
    cerr << "  Channels: " << sfInfo.channels << endl;
    cerr << "  Sample rate: " << sfInfo.samplerate << endl;
    cerr << "  Frames: " << sfInfo.frames << endl;
    
    if (sfInfo.channels != 1) {
        cerr << "Warning: Expected mono audio, got " << sfInfo.channels << " channels" << endl;
    }
    
    // Read entire file
    vector<float> audioData(sfInfo.frames);
    sf_count_t numFrames = sf_readf_float(infile, audioData.data(), sfInfo.frames);
    sf_close(infile);
    
    if (numFrames != sfInfo.frames) {
        cerr << "Warning: Read " << numFrames << " frames, expected " << sfInfo.frames << endl;
    }
    
    // Extract FFT features using FFTW
    int fftwBins = BLOCK_SIZE / 2;
    
    double* inBuffer = (double*) fftw_malloc(sizeof(double) * BLOCK_SIZE);
    double* outBuffer = (double*) fftw_malloc(sizeof(double) * BLOCK_SIZE);
    
    fftw_plan plan = fftw_plan_r2r_1d(BLOCK_SIZE, inBuffer, outBuffer, FFTW_R2HC, FFTW_MEASURE);
    
    // Process audio in frames
    for (int frame = 0; frame + BLOCK_SIZE <= (int)audioData.size(); frame += HOP_SIZE) {
        // Copy audio to FFT input with Hann window
        for (int i = 0; i < BLOCK_SIZE; i++) {
            double window = 0.5 * (1.0 - cos(2.0 * M_PI * i / (BLOCK_SIZE - 1)));
            inBuffer[i] = (double)audioData[frame + i] * window;
        }
        
        // Execute FFT
        fftw_execute(plan);
        
        // Compute power spectrum and normalize
        AudioToScoreAligner::DataSpectrum spectrum;
        spectrum.reserve(fftwBins);
        
        double totalPower = 0.0;
        
        // For R2HC format: outBuffer[0] is DC, outBuffer[1..N/2-1] are positive frequencies
        // outBuffer[N/2] is Nyquist (if N is even)
        for (int bin = 1; bin < fftwBins; bin++) {
            double real = outBuffer[bin];
            double imag = (bin < BLOCK_SIZE / 2) ? outBuffer[BLOCK_SIZE - bin] : 0;
            double power = real * real + imag * imag;
            spectrum.push_back(power);
            totalPower += power;
        }
        
        // Normalize
        if (totalPower > 0) {
            for (auto& val : spectrum) {
                val /= totalPower;
            }
        }
        
        features.push_back(spectrum);
    }
    
    fftw_destroy_plan(plan);
    fftw_free(inBuffer);
    fftw_free(outBuffer);
    
    cerr << "Extracted " << features.size() << " frames" << endl;
    
    return features;
}

// Write alignment results to JSON file
void writeJSON(const string& outputFile, 
               const AudioToScoreAligner::AlignmentResults& alignmentResults,
               const Score::MusicalEventList& eventList,
               float sampleRate,
               int hopSize,
               float firstFrameTimeSeconds) {
    
    ofstream outfile(outputFile);
    if (!outfile.is_open()) {
        cerr << "Error opening output file: " << outputFile << endl;
        return;
    }
    
    outfile << "[\n";
    
    for (size_t i = 0; i < alignmentResults.size(); i++) {
        int frameIndex = alignmentResults[i];
        
        // Convert frame index to seconds
        // frameIndex is in hop_size units, so multiply by hopSize to get samples
        // then divide by sample rate to get seconds
        float onsetSeconds = firstFrameTimeSeconds + (float)(frameIndex * hopSize) / sampleRate;
        
        // Get note ID from event
        string noteId = "unknown";
        if (i < eventList.size() && !eventList[i].notes.empty()) {
            // Use first note's ID (or could combine multiple notes)
            noteId = eventList[i].notes[0].noteId;
        }
        
        // Write JSON object
        outfile << "  {\n";
        outfile << "    \"xml_id\": \"" << noteId << "\",\n";
        outfile << "    \"obs_mean_onset\": " << fixed << setprecision(6) << onsetSeconds << "\n";
        outfile << "  }";
        
        if (i < alignmentResults.size() - 1) {
            outfile << ",";
        }
        outfile << "\n";
    }
    
    outfile << "]\n";
    outfile.close();
    
    cerr << "Wrote JSON output to: " << outputFile << endl;
}

int main(int argc, char* argv[]) {
    if (argc < 5) {
        cerr << "Usage: " << argv[0] << " <audio.wav> <score.solo> <score.meter> <output.json>" << endl;
        cerr << "Example: " << argv[0] << " recording.wav score.solo score.meter results.json" << endl;
        return 1;
    }
    
    string wavFile = argv[1];
    string soloFile = argv[2];
    string meterFile = argv[3];
    string jsonFile = argv[4];
    
    cerr << "Loading audio: " << wavFile << endl;
    auto features = extractFeaturesFromWAV(wavFile);
    
    if (features.empty()) {
        cerr << "Error: No features extracted from audio" << endl;
        return 1;
    }
    
    cerr << "Creating aligner..." << endl;
    AudioToScoreAligner aligner(SAMPLE_RATE, HOP_SIZE, -1, -1, -1, -1);
    
    cerr << "Loading score files..." << endl;
    if (!aligner.loadAScoreFromPath(soloFile, meterFile, BLOCK_SIZE)) {
        cerr << "Error: Failed to load score files" << endl;
        return 1;
    }
    
    const Score::MusicalEventList& eventList = aligner.getScore().getMusicalEvents();
    cerr << "Score loaded with " << eventList.size() << " events" << endl;
    
    cerr << "Supplying features to aligner..." << endl;
    for (const auto& feature : features) {
        aligner.supplyFeature(feature);
    }
    
    cerr << "Running alignment..." << endl;
    AudioToScoreAligner::AlignmentResults results = aligner.align();
    
    cerr << "Alignment complete. Got " << results.size() << " onset frames" << endl;
    
    if (results.size() != eventList.size()) {
        cerr << "Warning: Result count (" << results.size() << ") doesn't match event count (" << eventList.size() << ")" << endl;
    }
    
    // Write JSON output
    writeJSON(jsonFile, results, eventList, SAMPLE_RATE, HOP_SIZE, 0.0);
    
    return 0;
}
