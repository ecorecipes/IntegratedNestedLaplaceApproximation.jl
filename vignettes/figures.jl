# Shared by the Julia vignettes: `png_figure(p)` shows a plot as a PNG image in
# every output format (gfm, html and pdf). Maps and other plots with many
# elements make large SVG files, so the vignettes show them as PNG images and
# keep simple line plots as SVG (see STYLE.md). Outside Quarto, in the REPL or
# VS Code, a `png_figure` displays as the plot itself.
using Plots

struct PNGFigure
    plot::Plots.Plot
    dpi::Int
end

"""
    png_figure(p; dpi = 150)

The plot `p` as a PNG image at `dpi` dots per inch. Plots' sizes are in pixels
at 100 per inch, so a plot of `size = (560, 600)` becomes a 5.6 × 6 inch image
of about 840 × 900 pixels.
"""
png_figure(p::Plots.Plot; dpi::Integer = 150) = PNGFigure(plot!(p; dpi), dpi)

Base.showable(::MIME"image/png", ::PNGFigure) = true
Base.display(f::PNGFigure) = display(f.plot)

function Base.show(io::IO, mime::MIME"image/png", f::PNGFigure)
    buffer = IOBuffer()
    show(buffer, mime, f.plot)
    write(io, with_resolution(take!(buffer), f.dpi))
    return nothing
end

# The PNG with a pHYs chunk recording its resolution, which Plots does not
# write: Quarto then shows the image at its size in inches (and the PDF fits
# it on the page) rather than at one pixel per CSS pixel.
function with_resolution(png::Vector{UInt8}, dpi::Integer)
    ihdr_end = 8 + 4 + 4 + 13 + 4                  # signature, then the IHDR chunk
    ppm = hton(round(UInt32, dpi / 0.0254))        # pixels per metre
    data = vcat(Vector{UInt8}(b"pHYs"), reinterpret(UInt8, [ppm, ppm]), UInt8[1])
    chunk = vcat(reinterpret(UInt8, [hton(UInt32(9))]), data, reinterpret(UInt8, [hton(png_crc(data))]))
    return vcat(png[1:ihdr_end], chunk, png[ihdr_end+1:end])
end

function png_crc(bytes)
    c = 0xffffffff
    for b in bytes
        c ⊻= b
        for _ in 1:8
            c = (c >> 1) ⊻ (0xedb88320 * (c & 0x00000001))
        end
    end
    return ~c
end

nothing  # so that include("../figures.jl") prints nothing
