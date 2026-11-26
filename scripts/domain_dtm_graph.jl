# Full-domain DTM with the river graph overlaid and the small-domain extent boxed.
#
# Context figure for the WflowRoutingGNN evaluation: shows the physical basin (wflow_dem
# terrain) of the FULL sava domain, the trained model's river GRAPH (nodes = river cells,
# edges = downstream routing links) drawn on top in geographic coordinates, and a rectangle
# outlining the SMALL-domain sub-region used for the fast A/B experiments. Purely spatial /
# post-hoc: reads the full staticmaps DTM + the run's prep bundle (node↔cell map + edges) and
# the small-domain staticmaps for its bounding box. No model or rollout needed.
#
# Writes:
#   plots/domain_dtm_graph.png
#
# Usage:
#   julia --project=. scripts/domain_dtm_graph.jl <run_dir>
#         [--staticmaps PATH] [--small-staticmaps PATH] [--out PATH]
#     <run_dir>          full-domain run folder with prep/preprocessed.jld2 and model/*.toml
#     --staticmaps       full-domain staticmaps.nc (default: resolved from the run's data settings)
#     --small-staticmaps small-domain staticmaps.nc for the inset box
#                        (default: models/sava_small_v081/staticmaps.nc next to the repo)
#     --out              output PNG path (default: <run_dir>/plots/domain_dtm_graph.png)

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using NCDatasets
using Statistics
using Printf

# Read the DTM (longitude, latitude) grid + axes from a staticmaps file.
function _dtm(staticmaps_file)
    NCDataset(staticmaps_file, "r") do ds
        dv = haskey(ds, "wflow_dem") ? "wflow_dem" :
             (haskey(ds, "dem_subgrid") ? "dem_subgrid" : error("no DEM in staticmaps"))
        dem = Float64.(coalesce.(ds[dv][:, :], NaN))
        lon = Float64.(ds["longitude"][:]); lat = Float64.(ds["latitude"][:])
        (; dem, lon, lat)
    end
end

# lon/lat bounding box (cell centres, expanded by half a cell to pixel edges) of a staticmaps.
function _bbox(staticmaps_file)
    d = _dtm(staticmaps_file)
    dlon = length(d.lon) > 1 ? abs(d.lon[2] - d.lon[1]) : 0.0
    dlat = length(d.lat) > 1 ? abs(d.lat[2] - d.lat[1]) : 0.0
    (; lon0 = minimum(d.lon) - dlon / 2, lon1 = maximum(d.lon) + dlon / 2,
       lat0 = minimum(d.lat) - dlat / 2, lat1 = maximum(d.lat) + dlat / 2)
end

function main(argv)
    pos = String[]; staticmaps = nothing; small_sm = nothing; outpath = nothing; fs = 34
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--fontsize";         fs = parse(Int, argv[i+1]); i += 2
        elseif a == "--staticmaps";   staticmaps = argv[i+1]; i += 2
        elseif a == "--small-staticmaps"; small_sm = argv[i+1]; i += 2
        elseif a == "--out";          outpath = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/domain_dtm_graph.jl <run_dir> [--staticmaps PATH] [--small-staticmaps PATH] [--out PATH]")
    run_dir = abspath(pos[1])
    dirs = W._run_dirs(run_dir); mkpath(dirs.plots)
    model_dir = isfile(joinpath(dirs.model, "data_settings.toml")) ? dirs.model : run_dir
    ds = W.load_data_settings(joinpath(model_dir, "data_settings.toml"))
    sm = staticmaps === nothing ? W.resolve_staticmaps(ds.wflow_model_path, run_dir) : String(staticmaps)
    if small_sm === nothing
        cand = joinpath(dirname(sm), "..", "sava_small_v081", "staticmaps.nc")
        small_sm = isfile(cand) ? cand : nothing
    end

    prep = W.load_prep(run_dir)
    g = _dtm(sm)
    # node geographic coordinates from the node↔cell map (rows index longitude, cols index latitude)
    nlon = [g.lon[prep.grid.rows[i]] for i in eachindex(prep.grid.rows)]
    nlat = [g.lat[prep.grid.cols[i]] for i in eachindex(prep.grid.cols)]

    # heatmap wants ascending axes; latitude is stored descending.
    latasc = reverse(g.lat)
    demasc = reverse(g.dem, dims = 2)

    # fixed canvas: large fonts are intentional (slide-deck legibility)
    fig = Figure(size = (1180, 820), fontsize = fs)
    ax = Axis(fig[1, 1]; xlabel = "longitude [°E]", ylabel = "latitude [°N]",
              title = "Sava basin — DTM & routing graph",
              aspect = DataAspect())
    hm = heatmap!(ax, g.lon, latasc, demasc; colormap = :terrain, colorrange = (0, maximum(filter(isfinite, g.dem))))
    Colorbar(fig[1, 2], hm; label = "elevation  wflow_dem  [m]")

    # graph edges (downstream routing links) as line segments
    segs = Vector{Point2f}(undef, 2 * length(prep.edge_src))
    @inbounds for e in eachindex(prep.edge_src)
        s = prep.edge_src[e]; t = prep.edge_tgt[e]
        segs[2*e-1] = Point2f(nlon[s], nlat[s])
        segs[2*e]   = Point2f(nlon[t], nlat[t])
    end
    linesegments!(ax, segs; color = (:black, 0.7), linewidth = 1.2)

    # basin outlet = the pit (the single node with no downstream edge, i.e. never a source)
    outlet = only(setdiff(1:length(nlon), prep.edge_src))
    scatter!(ax, [nlon[outlet]], [nlat[outlet]]; marker = :circle, color = :red,
             strokecolor = :black, strokewidth = 1.5, markersize = 18, label = "basin outlet")
    text!(ax, nlon[outlet] - 0.08, nlat[outlet] + 0.12; text = "outlet", color = :black,
          fontsize = fs, font = :bold, align = (:right, :bottom))

    # small-domain box
    if small_sm !== nothing
        b = _bbox(small_sm)
        bx = [b.lon0, b.lon1, b.lon1, b.lon0, b.lon0]
        by = [b.lat0, b.lat0, b.lat1, b.lat1, b.lat0]
        lines!(ax, bx, by; color = :red, linewidth = 2.5, label = "small domain")
        text!(ax, b.lon1, b.lat0 - 0.03; text = "small domain", color = :red, fontsize = fs, align = (:right, :top))
    end

    limits!(ax, minimum(g.lon), maximum(g.lon), minimum(g.lat), maximum(g.lat))
    axislegend(ax; position = :lb, framevisible = true, labelsize = fs)

    out = outpath === nothing ? joinpath(dirs.plots, "domain_dtm_graph.png") : String(outpath)
    save(out, fig)

    nriv = length(nlon)
    println("\n=== domain DTM + graph : $run_dir ===")
    @printf("DTM grid %d×%d (lon×lat)   river nodes=%d   edges=%d\n",
            length(g.lon), length(g.lat), nriv, length(prep.edge_src))
    @printf("basin outlet (pit) node=%d  at lon %.3f, lat %.3f\n", outlet, nlon[outlet], nlat[outlet])
    if small_sm !== nothing
        b = _bbox(small_sm)
        @printf("small-domain box: lon %.3f–%.3f, lat %.3f–%.3f\n", b.lon0, b.lon1, b.lat0, b.lat1)
    end
    println("wrote:\n  ", out)
    return (; out, nlon, nlat)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
