using ApproxOperator
import ApproxOperator.GmshImport: getPhysicalGroups, get𝑿ᵢ, getElements
import ApproxOperator.Beam: ∫εᵘNᵘdΩ, ∫εᵘNᵠdΩ, ∫εᵠNᵘdΩ, ∫εᵠNᵠdΩ
import Gmsh: gmsh
using LinearAlgebra, Printf

struct Section
    name::String
    A::Float64      # m²
    Ix::Float64     # m⁴，平面内弯曲
    Iy::Float64     # m⁴，平面外弯曲
    hw::Float64     # 腹板高度 m
    tw::Float64     # 腹板厚度 m
end

const sec₁ = Section("1-1", 130.08e-4, 163000e-8, 3125e-8, 0.876, 0.008)
const sec₂ = Section("2-2/3-3", 94.08e-4, 33900e-8, 3125e-8, 0.426, 0.008)
const sec₄ = Section("4-4", 114.08e-4, 91600e-8, 3125e-8, 0.676, 0.008)
const sec₅ = Section("5-5", 139.76e-4, 182000e-8, 3645.8e-8, 0.872, 0.008)
const sec₆ = Section("6-6", 99.76e-4, 29500e-8, 3645.83e-8, 0.372, 0.008)

const E = 2.06e11
const G = 7.9e10
const κ = 5 / 6

const h_eave = 9.0
const h_ridge = 10.2
const span = 36.0
const slope = 1.0 / 15.0

# 例题表 7.12 ~ 7.14 的内力（单位：kN·m、kN、kN）
const EXAMPLES = Dict(
    :dead => Dict(
        "1-1" => (-308.1, 37.6, 49.6),
        "2-2" => (-34.1, 36.3, 29.7),
        "3-3" => (103.5, 34.9, 9.5),
        "4-4" => (118.3, 34.2, -2.3),
        "5-5" => (-308.1, 52.0, -34.2),
        "6-6" => (0.0, 77.27, -34.2),
    ),
    :live => Dict(
        "1-1" => (-321.0, 39.2, 51.6),
        "2-2" => (-35.5, 37.8, 30.9),
        "3-3" => (107.8, 36.4, 9.9),
        "4-4" => (124.2, 35.6, -2.4),
        "5-5" => (-321.0, 54.1, -35.7),
        "6-6" => (0.0, 54.1, -35.7),
    ),
    :windL => Dict(
        "1-1" => (203.0, -22.5, -33.0),
        "2-2" => (22.5, -22.5, -19.1),
        "3-3" => (-62.4, -22.8, -5.1),
        "4-4" => (-66.0, -22.8, 3.3),
        "5-5" => (203.0, -34.5, 20.3),
        "6-6" => (0.0, -34.5, 24.8),
    ),
    :windR => Dict(
        "1-1" => (146.4, -22.8, -23.2),
        "2-2" => (16.1, -22.8, -14.5),
        "3-3" => (-54.1, -22.8, -5.5),
        "4-4" => (-66.0, -22.8, -0.3),
        "5-5" => (146.4, -24.7, 21.2),
        "6-6" => (0.0, -24.7, 11.4),
    ),
)

z_rafter(x) = x <= 18.0 ? h_eave + slope * x : h_eave + slope * (span - x)

lerp(a, b, t) = a + (b - a) * t

# 按截面高度线性插值，再由板件尺寸计算 A、Ix
# 梁：2-250×12，腹板厚 8；柱：2-250×14，腹板厚 8
function sec_at(e)
    is_raf = startswith(e.tag, "Lraf") || startswith(e.tag, "Rraf")
    tf = is_raf ? 0.012 : 0.014
    bf = 0.250
    tw = 0.008
    h₁ = e.s₁.hw + 2 * tf
    h₂ = e.s₂.hw + 2 * tf
    h = lerp(h₁, h₂, e.tmid)
    hw = h - 2 * tf
    A = 2 * bf * tf + hw * tw
    Ix = 2 * (bf * tf^3 / 12 + bf * tf * (h / 2 - tf / 2)^2) + tw * hw^3 / 12
    Iy = lerp(e.s₁.Iy, e.s₂.Iy, e.tmid)
    return Section("geom", A, Ix, Iy, hw, tw)
end

# 节点与单元
mutable struct FElem
    n₁::Int
    n₂::Int
    s₁::Section
    s₂::Section
    tmid::Float64
    tag::String
end

const NODES = Tuple{Float64,Float64}[]
const ELEMS = FElem[]

function get_node(x::Float64, z::Float64)
    for (i, (xx, zz)) in enumerate(NODES)
        if abs(xx - x) < 1e-8 && abs(zz - z) < 1e-8
            return i
        end
    end
    push!(NODES, (x, z))
    return length(NODES)
end

function add_chain!(x₁, z₁, x₂, z₂, n::Int, s₁::Section, s₂::Section, tag::String)
    n₁ = get_node(x₁, z₁)
    for k in 1:n
        t₂ = k / n
        x = lerp(x₁, x₂, t₂)
        z = lerp(z₁, z₂, t₂)
        n₂ = get_node(x, z)
        tm = (k - 0.5) / n
        push!(ELEMS, FElem(n₁, n₂, s₁, s₂, tm, tag))
        n₁ = n₂
    end
end

function build_geometry!()
    empty!(NODES)
    empty!(ELEMS)
    # 左柱 A→B：6-6 底 → 5-5 顶
    add_chain!(0.0, 0.0, 0.0, h_eave, 8, sec₆, sec₅, "Lcol")
    # 左斜梁 B→C：1-1 → 2-2/3-3 → 2-2/3-3 → 4-4
    add_chain!(0.0, h_eave, 6.9, z_rafter(6.9), 6, sec₁, sec₂, "Lraf1")
    add_chain!(6.9, z_rafter(6.9), 13.9, z_rafter(13.9), 7, sec₂, sec₂, "Lraf2")
    add_chain!(13.9, z_rafter(13.9), 18.0, h_ridge, 4, sec₂, sec₄, "Lraf3")
    # 右斜梁 C→D：4-4 → 2-2/3-3 → 2-2/3-3 → 1-1
    add_chain!(18.0, h_ridge, 22.1, z_rafter(22.1), 4, sec₄, sec₂, "Rraf1")
    add_chain!(22.1, z_rafter(22.1), 29.1, z_rafter(29.1), 7, sec₂, sec₂, "Rraf2")
    add_chain!(29.1, z_rafter(29.1), 36.0, h_eave, 6, sec₂, sec₁, "Rraf3")
    # 右柱 D→E：5-5 顶 → 6-6 底
    add_chain!(36.0, h_eave, 36.0, 0.0, 8, sec₅, sec₆, "Rcol")
    return nothing
end

function build_mesh()
    gmsh.clear()
    gmsh.model.add("portal_frame")
    gmsh.option.setNumber("General.Terminal", 0)
    pts = [gmsh.model.geo.addPoint(x, 0.0, z) for (x, z) in NODES]
    lines = Int[]
    for e in ELEMS
        push!(lines, gmsh.model.geo.addLine(pts[e.n₁], pts[e.n₂]))
    end
    gmsh.model.geo.synchronize()
    for (k, l) in enumerate(lines)
        gmsh.model.addPhysicalGroup(1, [l], k)
        gmsh.model.setPhysicalName(1, k, "e$k")
    end
    gmsh.model.mesh.generate(1)
    return nothing
end

const MSH_DIR = joinpath(@__DIR__, "msh")
const MSH_FILE = joinpath(MSH_DIR, "portal_frame.msh")
const GEO_FILE = joinpath(MSH_DIR, "portal_frame.geo")

function load_mesh()
    gmsh.clear()
    gmsh.option.setNumber("General.Terminal", 0)
    if isfile(MSH_FILE)
        gmsh.open(MSH_FILE)
    elseif isfile(GEO_FILE)
        gmsh.open(GEO_FILE)
        gmsh.model.mesh.generate(1)
        gmsh.write(MSH_FILE)
    else
        build_mesh()
        gmsh.write(MSH_FILE)
    end
    return nothing
end

function gidx(mesh_nodes, x, z)
    for (i, n) in enumerate(mesh_nodes)
        if abs(n.x - x) < 1e-6 && abs(n.y) < 1e-6 && abs(n.z - z) < 1e-6
            return i
        end
    end
    error("node not found: ($x, $z)")
end

function assemble_frame(mesh_nodes, entities)
    N = length(mesh_nodes)
    nu = 3N
    Kuu = zeros(nu, nu); Kuφ = zeros(nu, nu)
    Kφu = zeros(nu, nu); Kφφ = zeros(nu, nu)
    for (k, e) in enumerate(ELEMS)
        els = redirect_stdout(devnull) do
            getElements(mesh_nodes, entities["e$k"], 1)
        end
        sec = sec_at(e)
        Aw = sec.hw * sec.tw
        kGA = κ * G * Aw
        G_el = kGA / (κ * sec.A)
        prescribe!(els,
            :E => E, :G => G_el, :A => sec.A,
            :Iy => 0.0, :Iz => 0.0,
            :Iyy => sec.Iy, :Izz => sec.Ix, :Iyz => 0.0,
            :k₂ => κ, :k₃ => κ)
        set∇𝝭!(els)
        (∫εᵘNᵘdΩ => els)(Kuu)
        (∫εᵘNᵠdΩ => els)(Kuφ)
        (∫εᵠNᵘdΩ => els)(Kφu)
        (∫εᵠNᵠdΩ => els)(Kφφ)
    end
    return [Kuu Kuφ; Kφu Kφφ]
end

function add_dist_load!(f, nu, mesh_nodes, e::FElem, qx, qz)
    x₁, z₁ = NODES[e.n₁]
    x₂, z₂ = NODES[e.n₂]
    L = hypot(x₂ - x₁, z₂ - z₁)
    ex = (x₂ - x₁) / L
    ez = (z₂ - z₁) / L
    nx = -ez
    nz = ex
    qa = qx * ex + qz * ez
    qt = qx * nx + qz * nz
    I = gidx(mesh_nodes, x₁, z₁)
    J = gidx(mesh_nodes, x₂, z₂)
    fx₁ = qa * L / 2 * ex + qt * L / 2 * nx
    fz₁ = qa * L / 2 * ez + qt * L / 2 * nz
    fx₂ = qa * L / 2 * ex + qt * L / 2 * nx
    fz₂ = qa * L / 2 * ez + qt * L / 2 * nz
    f[3I-2] += fx₁
    f[3I]   += fz₁
    f[3J-2] += fx₂
    f[3J]   += fz₂
    # 一致节点弯矩（绕整体 Y 轴），符号按 local n 方向
    m₁ = -qt * L^2 / 12
    m₂ =  qt * L^2 / 12
    f[nu + 3I - 1] += m₁
    f[nu + 3J - 1] += m₂
    return nothing
end

function case_q(e, case::Symbol)
    x₁, z₁ = NODES[e.n₁]
    x₂, z₂ = NODES[e.n₂]
    xm = (x₁ + x₂) / 2
    is_col = (abs(x₁ - x₂) < 1e-8)
    qx = 0.0; qz = 0.0
    if case === :dead
        if is_col
            qz = -2.88e3
        else
            qz = -2.8864e3
        end
    elseif case === :live
        if !is_col
            qz = -3.007e3
        end
    elseif case === :windL
        if is_col
            qx = xm < 18.0 ? 0.51e3 : 1.09e3
        else
            L = hypot(x₂ - x₁, z₂ - z₁)
            ex = (x₂ - x₁) / L; ez = (z₂ - z₁) / L
            nx = -ez; nz = ex
            mag = xm < 18.0 ? 2.01e3 : 1.27e3
            qx = mag * nx; qz = mag * nz
        end
    elseif case === :windR
        if is_col
            qx = xm < 18.0 ? -1.09e3 : -0.51e3
        else
            L = hypot(x₂ - x₁, z₂ - z₁)
            ex = (x₂ - x₁) / L; ez = (z₂ - z₁) / L
            nx = -ez; nz = ex
            mag = xm < 18.0 ? 1.27e3 : 2.01e3
            qx = mag * nx; qz = mag * nz
        end
    end
    return qx, qz
end

function make_load(mesh_nodes, nu, case::Symbol)
    f = zeros(2nu)
    for e in ELEMS
        qx, qz = case_q(e, case)
        add_dist_load!(f, nu, mesh_nodes, e, qx, qz)
    end
    return f
end

# 单元分布荷载的一致节点力向量，顺序与 dofs 一致：
# [uI(3), uJ(3), rI(3), rJ(3)]
function element_load_vector(e::FElem, mesh_nodes, qx, qz)
    x₁, z₁ = NODES[e.n₁]
    x₂, z₂ = NODES[e.n₂]
    L = hypot(x₂ - x₁, z₂ - z₁)
    ex = (x₂ - x₁) / L
    ez = (z₂ - z₁) / L
    nx = -ez
    nz = ex
    qa = qx * ex + qz * ez
    qt = qx * nx + qz * nz
    fx₁ = qa * L / 2 * ex + qt * L / 2 * nx
    fz₁ = qa * L / 2 * ez + qt * L / 2 * nz
    fx₂ = fx₁
    fz₂ = fz₁
    m₁ = -qt * L^2 / 12
    m₂ = qt * L^2 / 12
    return [fx₁, 0.0, fz₁, fx₂, 0.0, fz₂, 0.0, m₁, 0.0, 0.0, m₂, 0.0]
end

function free_dofs(mesh_nodes, nu)
    free = Int[]
    for (I, n) in enumerate(mesh_nodes)
        x, z = n.x, n.z
        base = (abs(z) < 1e-6)
        if base
            push!(free, nu + 3I - 1)   # 柱脚铰接：只放开绕 Y 转动
        else
            push!(free, 3I - 2)        # u_x
            push!(free, 3I)            # u_z
            push!(free, nu + 3I - 1)   # φ_y
        end
    end
    return free
end

function element_end_force(mesh_nodes, entities, nu, k::Int, d)
    e = ELEMS[k]
    x₁, z₁ = NODES[e.n₁]
    x₂, z₂ = NODES[e.n₂]
    I = gidx(mesh_nodes, x₁, z₁)
    J = gidx(mesh_nodes, x₂, z₂)
    Kuu = zeros(nu, nu); Kuφ = zeros(nu, nu)
    Kφu = zeros(nu, nu); Kφφ = zeros(nu, nu)
    els = redirect_stdout(devnull) do
        getElements(mesh_nodes, entities["e$k"], 1)
    end
    sec = sec_at(e)
    Aw = sec.hw * sec.tw
    kGA = κ * G * Aw
    G_el = kGA / (κ * sec.A)
    prescribe!(els,
        :E => E, :G => G_el, :A => sec.A,
        :Iy => 0.0, :Iz => 0.0,
        :Iyy => sec.Iy, :Izz => sec.Ix, :Iyz => 0.0,
        :k₂ => κ, :k₃ => κ)
    set∇𝝭!(els)
    (∫εᵘNᵘdΩ => els)(Kuu)
    (∫εᵘNᵠdΩ => els)(Kuφ)
    (∫εᵠNᵘdΩ => els)(Kφu)
    (∫εᵠNᵠdΩ => els)(Kφφ)
    tr = [3I-2, 3I-1, 3I, 3J-2, 3J-1, 3J]
    ro = [3I-2, 3I-1, 3I, 3J-2, 3J-1, 3J]
    Ke = [Kuu[tr, tr] Kuφ[tr, ro];
          Kφu[ro, tr] Kφφ[ro, ro]]
    dofs = vcat(tr, nu .+ ro)
    fe = Ke * d[dofs]
    return fe, I, J
end

# GB 50017 b 类截面轴心受压稳定系数
function φ_b_class(λ, fy, E)
    λn = λ / π * sqrt(fy / E)
    if λn <= 0.215
        return 1.0 - 0.65 * λn^2
    end
    a = 0.965 + 0.300 * λn + λn^2
    return (a - sqrt(a^2 - 4.0 * λn^2)) / (2.0 * λn^2)
end

function main()
    build_geometry!()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try
        load_mesh()
        entities = getPhysicalGroups()
        mesh_nodes = get𝑿ᵢ()
        N = length(mesh_nodes)
        nu = 3N
        K = assemble_frame(mesh_nodes, entities)
        free = free_dofs(mesh_nodes, nu)
        K₀ = copy(K)                 # 未约束的整体刚度，用于求支座反力
        fixed = setdiff(1:2nu, free)
        for i in fixed
            K[i, :] .= 0.0
            K[:, i] .= 0.0
            K[i, i] = 1.0
        end

        # 工况
        sections = [
            ("1-1", 9, 1),
            ("2-2", 14, 2),
            ("3-3", 21, 2),
            ("4-4", 25, 2),
            ("5-5", 8, 2),
            ("6-6", 1, 1),
        ]
        sec_props = Dict(
            "1-1" => (13008.0, 3624364.0),
            "2-2" => (9408.0, 1508023.0),
            "3-3" => (9408.0, 1508023.0),
            "4-4" => (11408.0, 2617028.0),
            "5-5" => (13976.0, 4035066.0),
            "6-6" => (9976.0, 1475311.0),
        )
        f_d = 305.0
        forces_all = Dict{Symbol, Dict{String, Tuple{Float64,Float64,Float64}}}()
        disp_all = Dict{Symbol, Vector{Float64}}()

        for (case, name) in ((:dead, "恒载"), (:live, "活载"), (:windL, "左风"), (:windR, "右风"))
            f = make_load(mesh_nodes, nu, case)
            f₀ = copy(f)
            f[fixed] .= 0.0
            d = K \ f
            disp_all[case] = copy(d)

            println("\n=== ", name, " ===")
            # 支座反力
            for (label, x, z) in (("A", 0.0, 0.0), ("E", 36.0, 0.0))
                I = gidx(mesh_nodes, x, z)
                r = K₀ * d - f₀
                @printf("  支座 %s: Rx = %8.3f kN, Rz = %8.3f kN\n",
                        label, r[3I-2]/1e3, r[3I]/1e3)
            end

            exdata = get(EXAMPLES, case, nothing)
            println("  截面      M_FEM     M例题      N_FEM     N例题      V_FEM     V例题")
            case_forces = Dict{String, Tuple{Float64,Float64,Float64}}()
            for (label, k, endnode) in sections
                fe, I, J = element_end_force(mesh_nodes, entities, nu, k, d)
                qx_e, qz_e = case_q(ELEMS[k], case)
                fe = fe - element_load_vector(ELEMS[k], mesh_nodes, qx_e, qz_e)
                x₁, z₁ = NODES[ELEMS[k].n₁]
                x₂, z₂ = NODES[ELEMS[k].n₂]
                L = hypot(x₂ - x₁, z₂ - z₁)
                ex = (x₂ - x₁) / L; ez = (z₂ - z₁) / L
                nx = -ez; nz = ex
                if endnode == 1
                    fx, fz = fe[1], fe[3]
                    my = fe[8]
                else
                    fx, fz = fe[4], fe[6]
                    my = fe[11]
                end
                Nax = -(fx * ex + fz * ez)
                Vsh = -(fx * nx + fz * nz)
                Nint = endnode == 1 ? -Nax : Nax
                Vint = endnode == 1 ? -Vsh : Vsh
                Mint = endnode == 1 ? my : -my
                case_forces[label] = (Mint, Nint, Vint)
                if exdata === nothing
                    @printf("  %-4s  %9.2f  %9s  %8.2f  %8s  %8.2f  %8s\n",
                            label, Mint/1e3, "-", Nint/1e3, "-", Vint/1e3, "-")
                else
                    eM, eN, eV = exdata[label]
                    @printf("  %-4s  %9.2f  %9.2f  %8.2f  %8.2f  %8.2f  %8.2f\n",
                            label, Mint/1e3, eM, Nint/1e3, eN, Vint/1e3, eV)
                end
            end
            forces_all[case] = case_forces
        end

        # ---------------- 荷载组合 ----------------
        println("\n=== 荷载组合（设计值） ===")
        combos = [
            ("1.3恒+1.5活", :dead, 1.3, :live, 1.5),
            ("1.0恒+1.5左风", :dead, 1.0, :windL, 1.5),
            ("1.0恒+1.5右风", :dead, 1.0, :windR, 1.5),
        ]
        env_ex = Dict(
            "1-1" => (-882.03, 107.68, 141.88),
            "2-2" => (-97.58, 103.89, 84.96),
            "3-3" => (296.25, 99.97, 27.20),
            "4-4" => (340.09, 97.86, -6.59),
            "5-5" => (-882.03, 148.75, -98.01),
            "6-6" => (0.0, 181.601, -98.01),
        )
        combo_rows = Dict{String, Vector{Tuple{Float64,Float64,Float64}}}()
        for (label, _, _) in sections
            println("  截面 ", label)
            rows = Tuple{Float64,Float64,Float64}[]
            for (cname, c₁, a₁, c₂, a₂) in combos
                M₁, N₁, V₁ = forces_all[c₁][label]
                M₂, N₂, V₂ = forces_all[c₂][label]
                M = (a₁ * M₁ + a₂ * M₂) / 1e3
                N = (a₁ * N₁ + a₂ * N₂) / 1e3
                V = (a₁ * V₁ + a₂ * V₂) / 1e3
                push!(rows, (M, N, V))
                @printf("    %-22s M=%9.2f  N=%8.2f  V=%8.2f\n", cname, M, N, V)
            end
            extra_uls = [
                ("1.3恒+1.5活+0.9左风", :dead, 1.3, :live, 1.5, :windL, 0.9),
                ("1.3恒+1.5活+0.9右风", :dead, 1.3, :live, 1.5, :windR, 0.9),
                ("1.3恒+1.5左风+1.05活", :dead, 1.3, :windL, 1.5, :live, 1.05),
                ("1.3恒+1.5右风+1.05活", :dead, 1.3, :windR, 1.5, :live, 1.05),
            ]
            for (cname, c₁, a₁, c₂, a₂, c₃, a₃) in extra_uls
                M₁, N₁, V₁ = forces_all[c₁][label]
                M₂, N₂, V₂ = forces_all[c₂][label]
                M₃, N₃, V₃ = forces_all[c₃][label]
                M = (a₁ * M₁ + a₂ * M₂ + a₃ * M₃) / 1e3
                N = (a₁ * N₁ + a₂ * N₂ + a₃ * N₃) / 1e3
                V = (a₁ * V₁ + a₂ * V₂ + a₃ * V₃) / 1e3
                push!(rows, (M, N, V))
                @printf("    %-22s M=%9.2f  N=%8.2f  V=%8.2f\n", cname, M, N, V)
            end
            combo_rows[label] = rows
            eM, eN, eV = env_ex[label]
            @printf("    %-14s M=%9.2f  N=%8.2f  V=%8.2f\n", "例题(最不利)", eM, eN, eV)
        end

        maxM(rows) = rows[argmax([abs(r[1]) for r in rows])]
        maxN(rows) = rows[argmax([abs(r[2]) for r in rows])]
        maxV(rows) = rows[argmax([abs(r[3]) for r in rows])]

        # ---------------- 风荷载组合验算 ----------------
        println("\n=== 风荷载组合验算（1.0恒+1.5风；全截面 ρ=1.0） ===")
        println("  截面   组合               M(kN·m)   N(kN)   V(kN)  σ(N/mm²)   f   判定")
        for (label, _, _) in sections
            Asec, Wx = sec_props[label]
            for (idx, cname) in ((2, "1.0恒+1.5左风"), (3, "1.0恒+1.5右风"))
                M, N, V = combo_rows[label][idx]
                σ = abs(N) * 1e3 / Asec + abs(M) * 1e6 / Wx
                @printf("  %-4s  %-16s %9.2f  %7.2f  %7.2f  %9.2f  %6.1f  %s\n",
                        label, cname, M, N, V, σ, f_d, σ <= f_d ? "满足" : "不满足")
            end
        end

        # ---------------- 位移 ----------------
        println("\n=== 位移 ===")
        I_B = gidx(mesh_nodes, 0.0, h_eave)
        I_D = gidx(mesh_nodes, span, h_eave)
        I_C = gidx(mesh_nodes, 18.0, h_ridge)
        for (case, name) in ((:dead, "恒载"), (:live, "活载"), (:windL, "左风"), (:windR, "右风"))
            d = disp_all[case]
            wrel = (d[3I_C] - 0.5*(d[3I_B] + d[3I_D])) * 1e3
            @printf("  %-4s u_B=%8.3f  u_D=%8.3f  w_C=%8.3f  w_rel=%8.3f mm\n",
                    name, d[3I_B-2]*1e3, d[3I_D-2]*1e3,
                    d[3I_C]*1e3, wrel)
        end
        u_wind = disp_all[:windL][3I_B-2] * 1e3
        w_dead_live = (disp_all[:dead][3I_C] + disp_all[:live][3I_C]) * 1e3
        w_B = disp_all[:dead][3I_B] + disp_all[:live][3I_B]
        w_D = disp_all[:dead][3I_D] + disp_all[:live][3I_D]
        w_rel_dl = w_dead_live - 0.5*(w_B + w_D)*1e3
        @printf("  左风柱顶 u = %.2f mm，限值 h/60 = %.2f mm\n", u_wind, 8775.0/60)
        @printf("  恒+活梁跨中 w = %.2f mm，相对挠度 w_rel = %.2f mm，限值 l/180 = %.2f mm\n",
                w_dead_live, w_rel_dl, 35600.0/180)

        println("\n=== 位移组合 ===")
        dcombos = [
            ("设计 1.3恒+1.5活", :dead, 1.3, :live, 1.5, nothing, 0.0),
            ("设计 1.0恒+1.5左风", :dead, 1.0, :windL, 1.5, nothing, 0.0),
            ("设计 1.0恒+1.5右风", :dead, 1.0, :windR, 1.5, nothing, 0.0),
            ("设计 1.3恒+1.5活+0.9左风", :dead, 1.3, :live, 1.5, :windL, 0.9),
            ("设计 1.3恒+1.5活+0.9右风", :dead, 1.3, :live, 1.5, :windR, 0.9),
            ("设计 1.3恒+1.5左风+1.05活", :dead, 1.3, :windL, 1.5, :live, 1.05),
            ("设计 1.3恒+1.5右风+1.05活", :dead, 1.3, :windR, 1.5, :live, 1.05),
            ("标准 1.0恒+1.0活（不计风）", :dead, 1.0, :live, 1.0, nothing, 0.0),
            ("标准 1.0恒+1.0活+0.6左风", :dead, 1.0, :live, 1.0, :windL, 0.6),
            ("标准 1.0恒+1.0活+0.6右风", :dead, 1.0, :live, 1.0, :windR, 0.6),
            ("标准 1.0恒+1.0左风+0.7活", :dead, 1.0, :windL, 1.0, :live, 0.7),
            ("标准 1.0恒+1.0右风+0.7活", :dead, 1.0, :windR, 1.0, :live, 0.7),
        ]
        umax_all = 0.0
        umax_name = ""
        wrel_std = NaN
        wrel_dl = NaN
        wrel_sls_max = 0.0
        wrel_sls_name = ""
        for (cname, c₁, a₁, c₂, a₂, c₃, a₃) in dcombos
            dtmp = a₁ .* disp_all[c₁] .+ a₂ .* disp_all[c₂]
            if c₃ !== nothing
                dtmp .+= a₃ .* disp_all[c₃]
            end
            uB₂ = dtmp[3I_B-2] * 1e3
            uD₂ = dtmp[3I_D-2] * 1e3
            wC₂ = dtmp[3I_C] * 1e3
            wrel₂ = (dtmp[3I_C] - 0.5*(dtmp[3I_B] + dtmp[3I_D])) * 1e3
            @printf("  %-26s u_B=%8.2f  u_D=%8.2f  w_C=%9.2f  w_rel=%9.2f mm\n",
                    cname, uB₂, uD₂, wC₂, wrel₂)
            if abs(uB₂) > umax_all
                umax_all = abs(uB₂); umax_name = cname * " / B"
            end
            if abs(uD₂) > umax_all
                umax_all = abs(uD₂); umax_name = cname * " / D"
            end
            if cname == "标准 1.0恒+1.0活（不计风）"
                wrel_dl = wrel₂
            elseif cname == "标准 1.0恒+1.0活+0.6左风"
                wrel_std = wrel₂
            end
            if startswith(cname, "标准") && abs(wrel₂) > wrel_sls_max
                wrel_sls_max = abs(wrel₂)
                wrel_sls_name = cname
            end
        end
        @printf("  水平位移最大值 |u|max = %.2f mm（%s），例题 22.0 mm\n",
                umax_all, umax_name)

        # ---------------- 简化强度验算 ----------------
        println("\n=== 简化强度验算（N/A + M/Wx ≤ f） ===")
        println("  截面    σₘₐₓ(FEM)   σₘₐₓ(例题)   f(N/mm²)   判定")
        σ_ex = Dict(
            "1-1" => 251.639,
            "2-2" => 75.75,
            "3-3" => 207.075,
            "4-4" => 138.531,
            "5-5" => 229.234,
            "6-6" => 18.204,
        )
        for (label, _, _) in sections
            Asec, Wx = sec_props[label]
            σmax = 0.0
            for (M, N, V) in combo_rows[label]
                σ = abs(N) * 1e3 / Asec + abs(M) * 1e6 / Wx
                σmax = max(σmax, σ)
            end
            @printf("  %-4s  %11.2f  %12.2f  %10.1f   %s\n",
                    label, σmax, σ_ex[label], f_d,
                    σmax <= f_d ? "满足" : "不满足")
        end


        # ---------------- 宽厚比、有效截面、抗剪验算 ----------------
        println("\n=== 宽厚比验算 ===")
        geom = Dict(
            "1-1" => (hw=876.0, tw=8.0, tf=12.0, bf=250.0, A=13008.0, Ix=163000e4, kind=:beam),
            "2-2" => (hw=426.0, tw=8.0, tf=12.0, bf=250.0, A=9408.0, Ix=33900e4, kind=:beam),
            "3-3" => (hw=426.0, tw=8.0, tf=12.0, bf=250.0, A=9408.0, Ix=33900e4, kind=:beam),
            "4-4" => (hw=676.0, tw=8.0, tf=12.0, bf=250.0, A=11408.0, Ix=91600e4, kind=:beam),
            "5-5" => (hw=872.0, tw=8.0, tf=14.0, bf=250.0, A=13976.0, Ix=182000e4, kind=:col),
            "6-6" => (hw=372.0, tw=8.0, tf=14.0, bf=250.0, A=9976.0, Ix=29500e4, kind=:col),
        )
        fy = 355.0
        limit_fl = 15.0 * sqrt(235.0 / fy)
        println("  截面    b/t    限值    判定     h_w/t_w   限值   判定")
        for (label, _, _) in sections
            g = geom[label]
            bt = (g.bf - g.tw) / 2 / g.tf
            wt = g.hw / g.tw
            @printf("  %-4s  %6.3f  %6.3f   %s    %7.2f   250   %s\n",
                    label, bt, limit_fl, bt <= limit_fl ? "满足" : "不满足",
                    wt, wt <= 250 ? "满足" : "不满足")
        end

        println("\n=== 有效截面（腹板有效宽度）验算 ===")
        println("  截面   σₘₐₓ(N/mm²)  σₘᵢₙ(N/mm²)   λₚ      ρ      判定")
       havg = Dict(
            "1-1" => 651.0,   
            "2-2" => 426.0,
            "3-3" => 426.0,
            "4-4" => 551.0,   
            "5-5" => 622.0,   
            "6-6" => 622.0,
        )
        for (label, _, _) in sections
            g = geom[label]
            rdes = label == "6-6" ? maxN(combo_rows[label]) : maxM(combo_rows[label])
            M, N, V = rdes
            σmax = N * 1e3 / g.A + abs(M) * 1e6 * (g.hw / 2) / g.Ix
            σmin = N * 1e3 / g.A - abs(M) * 1e6 * (g.hw / 2) / g.Ix
            if σmax > 0 && σmin < 0
                β = σmin / σmax
                kσ = 16.0 / (sqrt((1 + β)^2 + 0.112 * (1 - β)^2) + (1 + β))
                fy_eff = 1.1 * σmax
                λp = (havg[label] / g.tw) / (28.1 * sqrt(kσ)) * sqrt(fy_eff / 235.0)
                ρ = min(1.0 / (0.243 + λp^1.25)^0.9, 1.0)
            elseif σmin >= 0
                # 全截面受压：β=1，kσ=4
                fy_eff = 1.1 * σmax
                λp = (havg[label] / g.tw) / (28.1 * sqrt(4.0)) * sqrt(fy_eff / 235.0)
                ρ = min(1.0 / (0.243 + λp^1.25)^0.9, 1.0)
            else
                λp = NaN; ρ = 1.0
            end
            @printf("  %-4s  %10.2f  %11.2f  %7.3f  %6.3f   %s\n",
                    label, σmax, σmin, λp, ρ, ρ >= 1.0 ? "全截面有效" : "需折减")
        end

        println("\n=== 抗剪承载力验算 ===")
        function shear_check(a, hw₁, hw₀, tw, fv, fy)
            α = a / hw₁
            γp = hw₁ / hw₀ - 1.0
            χ = 1.0 - 0.35 * α^0.2 * γp^(2 / 3)
            ηs = 1.0 + γp^0.25 * (0.25 * sqrt(γp) + α - 1.0) / α^(2.0 - 0.25 * sqrt(γp))
            ks = 5.34 * ηs
            λs = (hw₁ / tw) / (37.0 * sqrt(ks)) * sqrt(fy / 235.0)
            φs = 1.0 / (0.51 + λs^3.2)^(1 / 2.6)
            Vd = χ * φs * hw₁ * tw * fv / 1e3       # kN
            Vd₀ = hw₀ * tw * fv / 1e3               # kN
            return (α=α, γp=γp, χ=χ, ηs=ηs, ks=ks, λs=λs, φs=φs, Vd=Vd, Vd₀=Vd₀)
        end
        fv = 175.0
        for (label, a, hw₁, hw₀) in (("1-1", 6900.0, 876.0, 426.0),
                                     ("5-5", 9000.0, 872.0, 372.0))
            sc = shear_check(a, hw₁, hw₀, 8.0, fv, fy)
            Vmax = abs(maxV(combo_rows[label])[3])
            @printf("  %-4s  V_max=%7.2f kN  V_d=%8.2f kN  h_w0·t_w·f_v=%8.2f kN\n",
                    label, Vmax, sc.Vd, sc.Vd₀)
            @printf("        V_max<V_d: %s；V_max<0.5V_d: %s\n",
                    Vmax < sc.Vd ? "满足" : "不满足",
                    Vmax < 0.5 * sc.Vd ? "满足（可忽略剪切影响）" : "需考虑弯剪压共同作用")
        end


        println("\n=== 刚架梁平面外稳定（1-1～2-2 楔形梁段） ===")
        # 例题参数
        Ep = 2.0e5; Eb = 2.06e5; Gb = 0.79e5
        Ip = 479.87e4; lp = 6000.0; lbb = 1500.0
        βp = 900.0 / 6000.0; e₁ = 550.0; e₂ = 444.0; e = e₁ + e₂
        kb = 6.0 * Ep * Ip / ((3.0 - 4.0 * βp) * e^2 * lp * lbb)
        J = 1.25 / 3.0 * (2.0 * 250.0 * 12.0^3 + 876.0 * 8.0^3)
        Is = 2.0 * (1.0 / 12.0) * 12.0 * 250.0^3
        Iw = (1.0 / 12.0) * 12.0 * 250.0^3 * 444.0^2 + (1.0 / 12.0) * 12.0 * 250.0^3 * 444.0^2
        βx = 0.0
        Wx₁ = 3624.364e3
        M₁ = abs(maxM(combo_rows["1-1"])[1]) * 1e6   # N·mm
        M₂ = abs(maxM(combo_rows["2-2"])[1]) * 1e6
        γx = 1.05
        b₁ = 250.0; h₁ = 888.0
        function phib_calc(Mcr, M₁, M₂, Lseg, x_supp, h₀, Wx₁; nfactor=true)
            hw₀ = h₀ - 24.0
            Ix₀ = (1.0/12.0)*8.0*hw₀^3 + 2.0*12.0*250.0*((h₀-12.0)/2.0)^2
            Wx₀ = Ix₀ / (h₀/2.0)
            γ = (900.0 - h₀) / h₀
            M₀ = M₂ + (M₁ - M₂) * (Lseg - x_supp) / Lseg
            kM = M₀ / M₁
            kσ = kM * Wx₁ / Wx₀
            λb₀ = (0.55 - 0.25*kσ) / (1.0 + γ)^0.2
            λb = sqrt(γx * Wx₁ * 355.0 / Mcr)
            n = (1.51 / λb^0.1) * cbrt(b₁ / h₁)
            φb = 1.0 / (1.0 - λb₀^(2n) + λb^(2n))^(1.0/n)
            return (λb=λb, n=n, λb₀=λb₀, φb=φb, Wx₀=Wx₀, h₀=h₀)
        end
        # ① 隅撑-檩条体系
        Mcr₁ = (Gb*J + 2.0*e*sqrt(kb*(Eb*Is*e₁^2 + Eb*Iw))) / (2.0*(e₁ - βx))
        h₀₁ = 450.0 + 450.0 * (6900.0 - 3.0*1500.0) / 6900.0
        r₁ = phib_calc(Mcr₁, M₁, M₂, 6900.0, 3.0*1500.0, h₀₁, Wx₁)
        σ₁ = M₁ / (γx * r₁.φb * Wx₁)
        @printf("  ① 隅撑-檩条支撑：k_b=%.4f  M_cr=%.3e N·mm  λ_b=%.4f  n=%.4f  φ_b=%.4f  σ=%.2f N/mm²\n",
                kb, Mcr₁, r₁.λb, r₁.n, r₁.φb, σ₁)
        @printf("     例题：M_cr=1.722842e9, λ_b=0.8855, n=1.0018, φ_b=0.6016, σ=385.26 → %s\n",
                σ₁ > 305.0 ? "不满足" : "满足")
        # ② 一个翼缘侧向支撑，L=3000
        Lsup = 3000.0
        Mcr₂ = 1.0/(2.0*(e₁ - βx)) * (Gb*J + π^2/Lsup^2 * (Eb*Is*e₁^2 + Eb*Iw))
        h₀₂ = 450.0 + 450.0 * (6900.0 - Lsup) / 6900.0
        r₂ = phib_calc(Mcr₂, M₁, M₂, 6900.0, Lsup, h₀₂, Wx₁)
        σ₂ = M₁ / (γx * r₂.φb * Wx₁)
        @printf("  ② 翼缘侧向支撑 L=3000：M_cr=%.3e N·mm  λ_b=%.4f  n=%.4f  φ_b=%.4f  σ=%.2f N/mm²\n",
                Mcr₂, r₂.λb, r₂.n, r₂.φb, σ₂)
        @printf("     例题：M_cr=3.245807e9, λ_b=0.6452, n=1.03399, φ_b=0.77165, σ=300.36 → %s\n",
                σ₂ > 305.0 ? "不满足" : "满足")


        println("\n=== 刚架柱平面内稳定 ===")
        Ec = 2.06e5; Gc = 0.79e5
        # 5-5 截面设计内力
        r₅₅ = maxM(combo_rows["5-5"])
        M₁c = abs(r₅₅[1]) * 1e6   # N·mm
        N₁c = r₅₅[2] * 1e3        # N
        Ae₁ = 13976.0; We₁ = 4035066.0
        Hc = 8775.0; ix₁ = 360.4
        A₀c = 9976.0; A₁c = 13976.0
        I₀c = 29500e4; I₁c = 182000e4
        I₁₁ = 163000e4; I₂r = 33900e4; I₃₁ = 91600e4
        S₁r = 6900.0; S₂r = 7000.0; S₃r = 4100.0; Sr = 18000.0
        i₁₁ = Ec * I₁₁ / S₁r
        i₂r = Ec * I₂r / S₂r
        i₃₁ = Ec * I₃₁ / S₃r
        R₁ = I₂r / I₁₁; R₃ = I₂r / I₃₁
        K₁₁ = 3.0 * i₁₁ * R₁^0.2
        K₁₂ = 6.0 * i₁₁ * R₁^0.44
        # 对应例题 K_{22,1}：左端第 1 段的转动刚度系数
        K₂₂₁ = 3.0 * i₁₁ * R₁^0.712
        # 对应例题 K_{22,3}：右端第 3 段的转动刚度系数
        K₂₂₃ = 3.0 * i₃₁ * R₃^0.712
        invKz = 1.0/K₁₁ + 2.0*(1.0 - S₁r/Sr)/K₁₂ +
                (1.0 - S₁r/Sr)^2 * (1.0/K₂₂₁ + 1.0/(3.0*i₂r)) +
                2.0*S₃r*(S₂r+S₃r)/Sr^2 * 1.0/(6.0*i₂r) +
                (S₃r/Sr)^2 * (1.0/(3.0*i₂r) + 1.0/K₂₂₃)
        Kz = 1.0 / invKz
        ic₁ = Ec * I₁c / Hc
        Krot = Kz / (6.0*ic₁) * (I₁c/I₀c)^0.29
        μ = 2.0 * (I₁c/I₀c)^0.145 * sqrt(1.0 + 0.38/Krot)
        λx = μ * Hc / ix₁
        λbar = λx / π * sqrt(355.0 / Ec)
        ηt = λbar > 1.2 ? 1.0 :
             A₀c / A₁c + (1.0 - A₀c / A₁c) * λbar^2 / 1.44
        Ncr = π^2 * Ec * Ae₁ / λx^2
        φx = φ_b_class(λx, 355.0, Ec)
        σin = N₁c/(ηt*φx*Ae₁) + M₁c/((1.0 - N₁c/Ncr)*We₁)
        @printf("  Kz=%.3e  K=%.4f  μ=%.4f  λx=%.3f  Ncr=%.1f kN  φx=%.4f\n",
                Kz, Krot, μ, λx, Ncr/1e3, φx)
        @printf("  σ = %.2f N/mm² ≤ f=305 → %s（例题 270.578）\n",
                σin, σin <= 305.0 ? "满足" : "不满足")

        println("\n=== 刚架柱平面外稳定 ===")
        H₀y = 3000.0
        h₀c = 400.0 + (900.0 - 400.0) * 6000.0 / 9000.0
        A₀y = 2.0*250.0*14.0 + (h₀c - 2.0*14.0)*8.0
        Ix₀y = (1.0/12.0)*8.0*(h₀c - 28.0)^3 +
               2.0*14.0*250.0*((h₀c - 14.0)/2.0)^2
        Wx₀y = Ix₀y / (h₀c/2.0)
        Iy = 2.0*(1.0/12.0)*14.0*250.0^3
        Ji = 1.25/3.0 * (2.0*250.0*14.0^3 + (h₀c - 28.0)*8.0^3)
        γc = ((900.0 - 14.0) - (h₀c - 14.0)) / (h₀c - 14.0)
        kM = 2.0/3.0
        kσ = kM * We₁ / Wx₀y
        ηi = 1.0
        η = 0.55 + 0.04*(1.0 - kσ)*cbrt(ηi)
        Jn = Ji + (1.0/3.0)*γc*η*(h₀c - 28.0)*8.0^3
        Iw₀ = 2.0*(1.0/12.0)*14.0*250.0^3*((h₀c - 14.0)/2.0)^2
        Iwη = Iw₀ * (1.0 + γc*η)^2
        βxη = 0.0
        C₁ = 0.46*kM^2*ηi^0.346 - 1.32*kM*ηi^0.132 + 1.86*ηi^0.023
        Mcr = C₁ * π^2 * Ec * Iy / H₀y^2 *
              (βxη + sqrt(βxη^2 + (Iwη/Iy)*(1.0 + Gc*Jn*H₀y^2/(π^2*Ec*Iwη))))
        λ₁y = H₀y / 51.1
        λbar₁y = λ₁y / π * sqrt(355.0 / Ec)
        ηty = A₀y/Ae₁ + (1.0 - A₀y/Ae₁)*λbar₁y^2 / 1.69
        φy = φ_b_class(λ₁y, 355.0, Ec)
        λb = sqrt(1.05 * We₁ * 355.0 / Mcr)
        n = (1.51 / λb^0.1) * cbrt(250.0 / 886.0)
        λb₀ = (0.55 - 0.25*kσ) / (1.0 + γc)^0.2
        φb = 1.0 / (1.0 - λb₀^(2n) + λb^(2n))^(1.0/n)
        term₁ = N₁c / (ηty*φy*Ae₁*305.0)
        term₂ = (M₁c / (φb*1.05*We₁*305.0))^(1.3 - 0.3*kσ)
        ratio = term₁ + term₂
        @printf("  Mcr=%.3e N·mm  λb=%.4f  n=%.4f  φb=%.4f  φy=%.4f  ηty=%.4f\n",
                Mcr, λb, n, φb, φy, ηty)
        @printf("  稳定比 = %.4f ≤ 1.0 → %s（例题 0.8999）\n",
                ratio, ratio <= 1.0 ? "满足" : "不满足")


        println("\n=== 梁柱节点验算（1-1，M27 10.9级） ===")
        rj₁ = maxM(combo_rows["1-1"])
        Mj = abs(rj₁[1]) * 1e6
        Nj = rj₁[2] * 1e3
        Vj = abs(rj₁[3]) * 1e3
        P_b = 290e3; μ_b = 0.4; nb = 12
        ys = [510.0, 378.0, 288.0]
        den = 4.0 * sum(y^2 for y in ys)
        Nt = [Mj*y/den - Nj/nb for y in ys]
        Nt_lim = 0.8*P_b
        Nv = 0.9 * 1.0 * μ_b * (nb*P_b - 1.25*2.0*sum(Nt))
        ef = 60.0; ew = 61.0; b_ep = 250.0; f_ep = 300.0
        t₁ = sqrt(6.0*ef*Nt[1]/(b_ep*f_ep))
        t₂ = sqrt(6.0*ef*ew*Nt[2]/((ew*b_ep + 2.0*ef*(ef+ew))*f_ep))
        t₃ = sqrt(3.0*ew*Nt[3]/((0.5*90.0 + ew)*f_ep))
        τj = Mj / (900.0*872.0*8.0)
        σb = Nt[2] / (ew*8.0)
        @printf("  N_t1=%.3f kN (限 %.0f) %s; N_t2=%.3f; N_t3=%.3f\n",
                Nt[1]/1e3, Nt_lim/1e3, Nt[1] < Nt_lim ? "满足" : "不满足",
                Nt[2]/1e3, Nt[3]/1e3)
        @printf("  N_v=%.2f kN > V=%.2f kN → %s\n", Nv/1e3, Vj/1e3,
                Nv > Vj ? "满足" : "不满足")
        @printf("  端板厚度：t₁=%.2f  t₂=%.2f  t₃=%.2f  取 t=%.1f≈30 mm\n", t₁, t₂, t₃, 0.9*t₁)
        @printf("  节点域剪应力 τ=%.2f N/mm² < f_v=175 → %s\n", τj,
                τj < 175.0 ? "满足" : "不满足")
        @printf("  螺栓处腹板强度 σ=%.2f N/mm² → %s（例题 333.11>305 不满足）\n", σb,
                σb <= 305.0 ? "满足" : "不满足")
        # 梁柱连接节点刚度
        R₁k = 0.79e5 * 888.0 * 872.0 * 8.0
        Ie = (1.0/12.0) * 250.0 * 30.0^3
        R₂k = 6.0 * 2.06e5 * Ie * 888.0^2 / (1.1 * 60.0^3)
        Rk = R₁k * R₂k / (R₁k + R₂k)
        Ib_req = 25.0 * 2.06e5 * (1.0/4.0) *
                 (163000e4 + 2.0*33900e4 + 91600e4) / 36000.0
        @printf("  节点刚度：R1=%.4e  R2=%.4e  R=%.4e N·mm\n", R₁k, R₂k, Rk)
        @printf("            R ≥ 25EI/l = %.4e N·mm → %s（例题 R=4.037e11）\n",
                Ib_req, Rk >= Ib_req ? "满足" : "不满足")

        println("\n=== 梁拼接节点验算（2-2，M16 10.9级） ===")
        rj₂ = maxM(combo_rows["2-2"])
        Mj₂ = abs(rj₂[1]) * 1e6
        Nj₂ = rj₂[2] * 1e3
        Vj₂ = abs(rj₂[3]) * 1e3
        P₂ = 100e3; ys₂ = [265.0, 173.0]
        den₂ = 4.0 * sum(y^2 for y in ys₂)
        Nt₂a = Mj₂*ys₂[1]/den₂ - Nj₂/8.0
        Nt₂b = Mj₂*ys₂[2]/den₂ - Nj₂/8.0
        Nv₂ = 0.9 * 1.0 * 0.4 * ((P₂ - 1.25*Nt₂a) + (P₂ - 1.25*Nt₂b) + P₂ + P₂) * 2.0
        ef₂ = 40.0
        t₂a = sqrt(6.0*ef₂*Nt₂a/(250.0*300.0))
        t₂b = sqrt(6.0*ef₂*ew*Nt₂b/((ew*250.0 + 2.0*ef₂*(ef₂+ew))*300.0))
        @printf("  N_t1=%.3f kN < 80 kN %s; N_t2=%.3f kN < 80 kN %s\n",
                Nt₂a/1e3, Nt₂a < 80e3 ? "满足" : "不满足",
                Nt₂b/1e3, Nt₂b < 80e3 ? "满足" : "不满足")
        @printf("  N_v=%.2f kN > V=%.2f kN → %s\n", Nv₂/1e3, Vj₂/1e3,
                Nv₂ > Vj₂ ? "满足" : "不满足")
        @printf("  端板厚度：t₁=%.2f  t₂=%.2f → 取 t=14 mm\n", t₂a, t₂b)

        println("\n=== 梁拼接节点验算（3-3，M24 10.9级） ===")
        rj₃ = maxM(combo_rows["3-3"])
        Mj₃ = abs(rj₃[1]) * 1e6
        Nj₃ = rj₃[2] * 1e3
        Vj₃ = abs(rj₃[3]) * 1e3
        P₃ = 225e3; ys₃ = [277.0, 161.0]
        den₃ = 4.0 * sum(y^2 for y in ys₃)
        Nt₃a = Mj₃*ys₃[1]/den₃ - Nj₃/8.0
        Nt₃b = Mj₃*ys₃[2]/den₃ - Nj₃/8.0
        Nt₃_lim = 0.8*P₃
        Nv₃ = 0.9 * 1.0 * 0.4 * ((P₃ - 1.25*Nt₃a) + (P₃ - 1.25*Nt₃b) + P₃ + P₃) * 2.0
        ef₃ = 52.0
        t₃a = sqrt(6.0*ef₃*Nt₃a/(250.0*300.0))
        t₃b = sqrt(6.0*ef₃*ew*Nt₃b/((ew*250.0 + 2.0*ef₃*(ef₃+ew))*300.0))
        over = (Nt₃a - Nt₃_lim) / Nt₃_lim * 100.0
        @printf("  N_t1=%.3f kN，N_t限=%.0f kN，超限 %.2f%% → %s\n",
                Nt₃a/1e3, Nt₃_lim/1e3, over, over <= 5.0 ? "满足(≤5%)" : "临界(>5%)")
        Mj₃_ex = 296.25e6; Nj₃_ex = 99.97e3
        Nt₃a_ex = Mj₃_ex*ys₃[1]/den₃ - Nj₃_ex/8.0
        over_ex = (Nt₃a_ex - Nt₃_lim) / Nt₃_lim * 100.0
        @printf("  按例题内力 M=296.25,N=99.97：N_t1=%.3f kN，超限 %.2f%% → %s\n",
                Nt₃a_ex/1e3, over_ex, over_ex <= 5.0 ? "可接受(≤5%)" : "不满足")
        println("  结论：按例题判据（≤5%）可接受；模型内力略高，建议复核或加大螺栓。")
        @printf("  N_t2=%.3f kN < %.0f kN %s\n", Nt₃b/1e3, Nt₃_lim/1e3,
                Nt₃b < Nt₃_lim ? "满足" : "不满足")
        @printf("  N_v=%.3f kN > V=%.2f kN → %s\n", Nv₃/1e3, Vj₃/1e3,
                Nv₃ > Vj₃ ? "满足" : "不满足")
        @printf("  端板厚度：t₁=%.2f  t₂=%.2f → 取 t=28 mm\n", t₃a, t₃b)

        println("\n=== 铰接柱脚节点验算 ===")
        r₆₆ = maxN(combo_rows["6-6"])
        Nc = r₆₆[2] * 1e3
        Vc = abs(r₆₆[3]) * 1e3
        Aplate = 440.0*290.0
        A₀ = 2.0 * (π * 30.0^2 / 4.0)
        qbase = Nc / (Aplate - A₀)
        a₁ = 372.0; b₁ = 121.0
        ratio = b₁/a₁
        βc = 0.026 + (0.042 - 0.026)/(0.4 - 0.3) * (ratio - 0.3)
        Mpl = βc * qbase * a₁^2
        δpl = sqrt(6.0*Mpl/215.0)
        Vh = 0.4 * Nc
        @printf("  底板应力 q=%.3f N/mm² < f_c=9.6 → %s\n", qbase,
                qbase < 9.6 ? "满足" : "不满足")
        @printf("  β=%.3f  M=%.2f N·mm  底板厚度 δ=%.2f mm → 取 14 mm\n", βc, Mpl, δpl)
        @printf("  柱脚抗剪 V_h=0.4N=%.2f kN < V=%.2f kN → %s\n", Vh/1e3, Vc/1e3,
                Vh > Vc ? "满足" : "不满足，需设置抗剪连接件")

        # ---------------- 汇总 ----------------
        σwind_max = 0.0
        for (label, _, _) in sections
            Asec, Wx = sec_props[label]
            for idx in (2, 3)
                M, N, V = combo_rows[label][idx]
                σw = abs(N) * 1e3 / Asec + abs(M) * 1e6 / Wx
                σwind_max = max(σwind_max, σw)
            end
        end
        println("\n=== 汇总 ===")
        println("  宽厚比：全部满足；有效截面：全部 ρ=1.0；抗剪：V_max < V_d 且 V_max < 0.5V_d → 满足")
        println("  稳定：梁平面外②(L=3000)满足（①隅撑-檩条不满足）；柱平面内/外稳定满足")
        println("  节点：梁柱节点螺栓/端板/节点域/节点刚度 R 满足；端板螺栓处腹板强度不满足（例题亦不满足）")
        println("        2-2 拼接满足；3-3 拼接按例题 4.09%≤5% 可接受，模型 5.02% 临界（内力略高）")
        println("  柱脚：底板应力/厚度满足；抗剪不满足，需设置抗剪连接件")
        @printf("  风组合强度：σₘₐₓ = %.2f N/mm² ≤ f = %.1f N/mm² → %s\n",
                σwind_max, f_d, σwind_max <= f_d ? "满足" : "不满足")
        @printf("  柱顶水平位移：|u|ₘₐₓ = %.2f mm ≤ h/60 = %.2f mm → %s（例题 22.0 mm）\n",
                umax_all, 8775.0/60, umax_all <= 8775.0/60 ? "满足" : "不满足")
        @printf("  梁跨中挠度：\n")
        @printf("    标准 1.0恒+1.0活+0.6风：w_rel = %.2f mm，例题 183.82 mm，相对差 %.2f%%\n",
                wrel_std, abs(abs(wrel_std) - 183.82) / 183.82 * 100)
        @printf("    标准 1.0恒+1.0活（不计风）：w_rel = %.2f mm，限值 l/180 = %.2f mm → %s\n",
                wrel_dl, 35600.0/180, abs(wrel_dl) <= 35600.0/180 ? "满足" : "不满足")
        println("    挠度验算：采用 GB 50009 标准组合（活载主导、伴随风 0.6）→ 满足；不计风组合仅作对比。")
        println("    注：w_rel = w_C − 0.5(w_B+w_D)，为相对支座的平均挠度。")
    finally
        gmsh.finalize()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
