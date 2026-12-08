using LinearAlgebra
using Statistics
using Random
using DSP
using Printf
using Plots

using SHA

# ==========================================
# 1. PARAMETERS & CONFIGURATION
# ==========================================
# Instead of interactive sliders, we define standard script variables.
# You can change these values manually to simulate different conditions.
const B = 500         # Signal bandwidth (Hz)
const SNR_DB = 10.0   # Signal-to-Noise Ratio (dB)

# ==========================================
# 2. FREQUENCY DOMAIN / SPECTRUM GENERATION
# ==========================================
println("--- Step 1: Generating Frequency Domain Plots ---")

f0 = 1000          # Carrier frequency
f = -3000:5:3000   # Frequency axis

# Define helper function for a clean spectral bump (Gaussian shape)
bump(f_axis, center, width) = exp.(-((f_axis .- center) ./ (width/3)).^2)

# 1. Original Spectrum X(f)
X = bump(f, f0, B) .+ bump(f, -f0, B)

# 2. Shifted Spectrum X(f + f0)
X_shifted = bump(f, 0, B) .+ bump(f, -2*f0, B)

# 3. Apply the Step Filter u(f + f0) -> Cuts off everything below -f0
filter_mask = [freq >= -f0 ? 2.0 : 0.0 for freq in f]
Xl = X_shifted .* filter_mask

# Generate the Plots
p1 = plot(f, X, label="Original X(f)", color=:blue, lw=2, title="1. Passband Spectrum")
vline!([-f0, f0], color=:gray, linestyle=:dash, label="f0 carriers")

p2 = plot(f, X_shifted, label="Shifted X(f+f₀)", color=:orange, lw=2, title="2. Shifted Spectrum")
plot!(f, filter_mask, label="2u(f+f₀) Filter", color=:green, linestyle=:dash, alpha=0.5)

p3 = plot(f, Xl, label="Complex Envelope Xₗ(f)", color=:purple, lw=2, fill=(0, 0.3, :purple), title="3. Final Lowpass Equivalent")
vline!([0], color=:red, linestyle=:dot, label="DC (0 Hz)")

# Display or save the spectrum plot
spectrum_plot = plot(p1, p2, p3, layout=(3,1), size=(800, 600), xlabel="Frequency (Hz)")
display(spectrum_plot) # Opens plot window if in an interactive IDE
savefig("spectrum_analysis.png")
println("Saved spectrum plot as 'spectrum_analysis.png'")

# ==========================================
# 3. COMMUNICATION CHANNEL FUNCTIONS
# ==========================================
function generate_bits(num_bits::Int)
    Random.seed!(34) # Seeded for consistency
    return rand(0:1, num_bits)
end

function add_awgn_channel(symbols::Vector{ComplexF64}, snr_db::Float64)
    signal_power = abs2.(symbols) |> mean
    snr_linear = 10^(snr_db / 10)
    noise_variance = 2.0 / snr_linear

    σ = sqrt(noise_variance / 2)

    # Generate independent Gaussian noise for I and Q
    noise = σ .* randn(length(symbols)) + (σ .* randn(length(symbols))) * im
    return symbols .+ noise
end

# ==========================================
# 4. CONSTELLATION SIMULATION
# ==========================================
println("\n--- Step 2: Simulating 4-QAM Constellation ---")

tx_bits = generate_bits(10000)

# Complex Conversion (4-QAM mapping)
tx_symbols = (2.0 .* tx_bits[1:2:end] .- 1) + (2.0 .* tx_bits[2:2:end] .- 1) * im

# Pass symbols through the AWGN channel using our set configuration
rx_symbols = add_awgn_channel(tx_symbols, SNR_DB)

# Receiver Slicing Logic
dec_bit1 = Int.(real.(rx_symbols) .> 0)
dec_bit2 = Int.(imag.(rx_symbols) .> 0)
assigned_quadrant = [string(dec_bit1[i], dec_bit2[i]) for i in 1:length(rx_symbols)]

# Plotting Constellation
constellation_plot = scatter(real.(rx_symbols), imag.(rx_symbols),
    group=assigned_quadrant,
    title="Decoded 4-QAM Constellation (SNR = $(SNR_DB) dB)",
    xlabel="In-phase (Real)",
    ylabel="Quadrature (Imag)",
    xlims=(-3, 3), ylims=(-3, 3),
    alpha=0.6, marker=:circle, markersize=4,
    palette=:tab10, legend=:topright, aspect_ratio=:equal)

scatter!([-1, -1, 1, 1], [-1, 1, -1, 1],
    color=:black, marker=:xcross, markersize=10, lw=3,
    label="Ideal Symbols")

display(constellation_plot)
savefig("constellation_plot.png")
println("Saved constellation plot as 'constellation_plot.png'")

# ==========================================
# 5. BER PERFORMANCE CURVE (SNR SWEEP)
# ==========================================
println("\n--- Step 3: Running BER Performance Sweep ---")

snr_range = 0.0:2.0:14.0
ber_results = zeros(length(snr_range))

sim_bits = rand(0:1, 1000000)
sim_symbols = (2.0 .* sim_bits[1:2:end] .- 1.0) + (2.0 .* sim_bits[2:2:end] .- 1.0) * im

for (idx, snr) in enumerate(snr_range)
    local rx_symbols = add_awgn_channel(sim_symbols, snr)

    rx_bits_I = Int.(real.(rx_symbols) .> 0)
    rx_bits_Q = Int.(imag.(rx_symbols) .> 0)

    rx_bits = zeros(Int, length(sim_bits))
    rx_bits[1:2:end] .= rx_bits_I
    rx_bits[2:2:end] .= rx_bits_Q

    bit_errors = sum(sim_bits .!= rx_bits)
    ber_results[idx] = bit_errors / length(sim_bits)
end

plotted_ber = [val == 0.0 ? 1e-6 : val for val in ber_results]
text_labels = [text(ber_results[i] == 0.0 ? "  0.0" : "  $(Printf.@sprintf("%.1e", ber_results[i]))", :left, :bottom, 9) for i in 1:length(snr_range)]

performance_plot = plot(snr_range, plotted_ber,
     yaxis=:log,
     title="4-QAM System Performance Curve",
     xlabel="SNR (dB)",
     ylabel="Bit Error Rate (BER)",
     marker=:circle, markersize=6,
     linewidth=2, color=:crimson,
     label="Simulated 4-QAM",
     grid=:true,
     ylims=(1e-6, 1.0),
     xlims=(-0.5, 16.0),
     xticks=0:1:15,
     series_annotations=text_labels)

display(performance_plot)
savefig("performance_curve.png")
println("Saved performance curve as 'performance_curve.png'")

# ==========================================
# 6. BIT-STREAM PACKET INSPECTION WINDOW
# ==========================================
println("\n--- Step 4: Packet Inspection Output ---")

function bytes2bits(bytes::Vector{UInt8})
    return [Int((b >> i) & 1) for b in bytes for i in 7:-1:0]
end

function bits2bytes(bits::Vector{Int})
    num_bytes = div(length(bits), 8)
    bytes = zeros(UInt8, num_bytes)
    for i in 1:num_bytes
        byte_bits = bits[(i-1)*8 + 1 : i*8]
        val = UInt8(0)
        for (idx, bit) in enumerate(byte_bits)
            val |= (UInt8(bit) << (7 - (idx - 1)))
        end
        bytes[i] = val
    end
    return bytes
end

payload_bits = generate_bits(1000)
tx_checksum_bytes = sha256(UInt8.(payload_bits))
tx_checksum_hex = bytes2hex(tx_checksum_bytes)

tx_hash_bits = bytes2bits(tx_checksum_bytes)

tx_symbols = (2.0 .* tx_hash_bits[1:2:end] .- 1.0) + (2.0 .* tx_hash_bits[2:2:end] .- 1.0) * im

# Reuses the script's global SNR configuration variable
rx_symbols_packet = add_awgn_channel(tx_symbols, SNR_DB)

rx_bits_I = Int.(real.(rx_symbols_packet) .> 0)
rx_bits_Q = Int.(imag.(rx_symbols_packet) .> 0)

rx_hash_bits = zeros(Int, length(tx_hash_bits))
rx_hash_bits[1:2:end] .= rx_bits_I
rx_hash_bits[2:2:end] .= rx_bits_Q

rx_checksum_bytes = bits2bytes(rx_hash_bits)
rx_checksum_hex = bytes2hex(rx_checksum_bytes)

bit_errors = sum(tx_hash_bits .!= rx_hash_bits)

# Text-based terminal replacement for the custom Pluto HTML styling window
println("=====================================================")
println("            --- Packet Inspection Window ---         ")
println("=====================================================")
println("[TX]:  ", tx_checksum_hex)

print("[RX]:  ")
for i in 1:length(tx_checksum_hex)
    if tx_checksum_hex[i] == rx_checksum_hex[i]
        print(rx_checksum_hex[i])
    else
        # Highlights errors in terminal output using ANSI red color formatting
        print("\e[1;31m", rx_checksum_hex[i], "\e[0m") 
    end
end
println()
println("-----------------------------------------------------")
@printf("Total Flipped Bits: %d / 256 bits\n", bit_errors)
if bit_errors == 0
    println("Link Status: \e[1;32m✓ INTEGRITY PASSED\e[0m")
else
    println("Link Status: \e[1;31m☓ CORRUPTED\e[0m")
end
println("=====================================================")
