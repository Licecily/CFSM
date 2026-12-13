using ApproxOperator
import ApproxOperator.GmshImport: getPhysicalGroups, get𝑿ᵢ, getElements
import ApproxOperator.Beam: ∫εᵘNᵘdΩ, ∫εᵘNᵠdΩ, ∫εᵠNᵘdΩ, ∫εᵠNᵠdΩ
import ApproxOperator.Elasticity: ∫vᵢtᵢdΓ
import Gmsh: gmsh
using LinearAlgebra, Printf

# ---------------- 荷载与几何 ----------------
const H  = [3.30, 3.30, 3.30, 3.35]
const Wx = [131.0, 103.0, 75.0, 47.0]
const Wy = [251.0, 190.0, 129.0, 68.3]
const γ  = 1.40       # 风荷载分项系数 γ_w

const Lxe = [41.6, 41.6, 41.6, 34.0]
const Lxi = [70.5, 78.6, 78.6, 54.7]
const Lye = [33.0, 33.0, 33.0, 33.0]
const Lyi = [116.8, 140.0, 140.0, 108.0]
const t₁ = [11.0, 10.0, 10.0, 10.0]

const Vhw = [20.24e3, 28.96e3, 28.96e3, 28.96e3]
const Vhwb = [28.64e3, 7.40e3, 7.40e3, 7.40e3]

# ---------------- 8.1.5 参数 ----------------
const Eₛ = 206000.0
const Ac   = 302.4
const s   = 75.0
const t₂  = 1.2
const Gₚ   = 1200.0
const ρ  = 1.05
const ω    = 1.0 / 938.0

const κ = 5 / 6
const A   = 1.0

struct Wall
    name::String
    dir::Symbol
    L::Vector{Float64}
end

# 组级墙清单：每方向 2 组
function build_walls()
    return [Wall("Xext", :X, Lxe),
            Wall("Xint", :X, Lxi),
            Wall("Yext", :Y, Lye),
            Wall("Yint", :Y, Lyi)]
end

# ---------------- 8.1.5 ----------------
function floor_forces(W::Vector{Float64})
    n = length(W)
    return [W[i] - (i < n ? W[i+1] : 0.0) for i in 1:n]
end

function wall_delta(b, h, V, t1)
    Δ1 = 2 * V * h^3 / (3 * Eₛ * Ac * b^2)
    Δ2 = s * V * h / (182 * ρ * Gₚ * t1 * t₂ * b)
    Δ3 = ω * (s / t₂) * sqrt(h / b) * (V / b)^2
    return Δ1, Δ2, Δ3
end

function group_stiffness(L, h, V, t1)
    V = max(V, 1.0)
    n = max(1, ceil(Int, L * 1000 / 6000))
    b = L * 1000 / n
    Δ1, Δ2, Δ3 = wall_delta(b, h * 1000, V / n, t1)
    Δ = Δ1 + Δ2 + Δ3
    return 1000 * V / Δ, Δ
end

# 8.1.5 刚度分项，用于输出 Δ1/Δ2/Δ3/K
function stiffness_components(L, h, V, t1)
    V = max(V, 1.0)
    n = max(1, ceil(Int, L * 1000 / 6000))
    b = L * 1000 / n
    Δ1, Δ2, Δ3 = wall_delta(b, h * 1000, V / n, t1)
    Δ = Δ1 + Δ2 + Δ3
    return (K = 1000 * V / Δ, Δ1 = Δ1, Δ2 = Δ2, Δ3 = Δ3, n = n, b = b)
end

# ---------------- 组级手算 ----------------
function hand_group(V, Le, Li, h, t1)
    Ve = V * Le / (Le + Li)
    Vi = V - Ve
    Ke = Ki = 0.0
    for _ in 1:200
        Ke, _ = group_stiffness(Le, h, Ve, t1)
        Ki, _ = group_stiffness(Li, h, Vi, t1)
        Ven = V * Ke / (Ke + Ki)
        abs(Ven - Ve) <= 1.0e-9 * V && (Ve = Ven; Vi = V - Ve; break)
        Ve = 0.5 * Ve + 0.5 * Ven
        Vi = V - Ve
    end
    Ke, _ = group_stiffness(Le, h, Ve, t1)
    Ki, _ = group_stiffness(Li, h, Vi, t1)
    Ktot = Ke + Ki
    return (V = [Ve, Vi], K = [Ke, Ki], Ktot = Ktot, Δh = (V / Ktot) / h)
end

# ---------------- 网格：每层 1 个 Beam 单元 ----------------
function build_mesh()
    gmsh.clear()
    gmsh.model.add("shear")
    zs = cumsum([0.0; H])
    pts = [gmsh.model.geo.addPoint(0.0, 0.0, z) for z in zs]
    lines = [gmsh.model.geo.addLine(pts[i], pts[i+1]) for i in 1:4]
    gmsh.model.geo.synchronize()
    for i in 1:4
        gmsh.model.addPhysicalGroup(1, [lines[i]], i)
        gmsh.model.setPhysicalName(1, i, "Ω$i")
    end
    gmsh.model.addPhysicalGroup(0, pts[2:end], 11)
    gmsh.model.setPhysicalName(0, 11, "Γf")
    gmsh.model.mesh.generate(1)
    return nothing
end

const MSH_DIR  = joinpath(@__DIR__, "msh")
const MSH_FILE = joinpath(MSH_DIR, "wind_shear.msh")
const GEO_FILE = joinpath(MSH_DIR, "wind_shear.geo")

# 优先读 msh/wind_shear.msh，找不到则由 .geo 或内存生成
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

# ---------------- 用 Beam 算子组装剪切层 ----------------
function assemble_shear(mesh_nodes, entities, Ks)
    nu = 3 * length(mesh_nodes)
    Kuu = zeros(nu, nu); Kuφ = zeros(nu, nu)
    Kφu = zeros(nu, nu); Kφφ = zeros(nu, nu)

    for i in 1:4
        κGA = Ks[i] * H[i]
        G = κGA / (κ * A)

        els = redirect_stdout(devnull) do
            getElements(mesh_nodes, entities["Ω$i"], 1)
        end
        prescribe!(els, :E => 1.0, :G => G, :A => A,
                        :Iy => 0.0, :Iz => 0.0,
                        :Iyy => 0.0, :Izz => 0.0, :Iyz => 0.0,
                        :k₂ => κ, :k₃ => κ)
        set∇𝝭!(els)
        (∫εᵘNᵘdΩ => els)(Kuu)
        (∫εᵘNᵠdΩ => els)(Kuφ)
        (∫εᵠNᵘdΩ => els)(Kφu)
        (∫εᵠNᵠdΩ => els)(Kφφ)
    end
    return [Kuu Kuφ; Kφu Kφφ]
end

# ---------------- 剪切层 FEM ----------------
function solve_fem(ws, dir, F, V0)
    n = length(ws)
    Vw = copy(V0)

    load_mesh()
    entities = getPhysicalGroups()
    mesh_nodes = get𝑿ᵢ()
    N = length(mesh_nodes); nu = 3N
    levels = cumsum(H)
    zvals = [ni.z for ni in mesh_nodes]
    floor_node = [argmin(abs.(zvals .- levels[j])) for j in 1:4]
    dof_inplane(I) = dir === :X ? 3I - 2 : 3I - 1
    free = [dof_inplane(floor_node[j]) for j in 1:4]

    # 楼层荷载用 Elasticity 的 ∫vᵢtᵢdΓ 装配
    lev = levels
    P_at(z) = begin
        j = argmin(abs.(lev .- z))
        abs(lev[j] - z) < 1.0e-8 ? F[j] : 0.0
    end
    els_f = redirect_stdout(devnull) do
        getElements(mesh_nodes, entities["Γf"], 1)
    end
    if dir === :X
        prescribe!(els_f, :t₁ => (x, y, z) -> P_at(z),
                          :t₂ => (x, y, z) -> 0.0,
                          :t₃ => (x, y, z) -> 0.0)
    else
        prescribe!(els_f, :t₁ => (x, y, z) -> 0.0,
                          :t₂ => (x, y, z) -> P_at(z),
                          :t₃ => (x, y, z) -> 0.0)
    end
    set𝝭!(els_f)
    fload = zeros(2nu)
    (∫vᵢtᵢdΓ => els_f)(fload)

    Kw = zeros(n, 4); Ks = zeros(4); U = zeros(4); drift = zeros(4)
    K = zeros(2nu, 2nu)

    for _ in 1:60
        fill!(Ks, 0.0)
        for i in 1:4, a in 1:n
            Kw[a, i], _ = group_stiffness(ws[a].L[i], H[i], Vw[a, i], t₁[i])
            Ks[i] += Kw[a, i]
        end
        K = assemble_shear(mesh_nodes, entities, Ks)

        d = zeros(2nu)
        d[free] = K[free, free] \ fload[free]

        for j in 1:4; U[j] = d[free[j]]; end
        for i in 1:4
            Δi = U[i] - (i > 1 ? U[i-1] : 0.0)
            drift[i] = Δi / H[i]
            Vi = Ks[i] * Δi
            for a in 1:n
                Vw[a, i] = 0.5 * Vw[a, i] + 0.5 * (Kw[a, i] / Ks[i] * Vi)
            end
        end
    end

    # 收敛后再解一次
    fill!(Ks, 0.0)
    for i in 1:4, a in 1:n
        Kw[a, i], _ = group_stiffness(ws[a].L[i], H[i], Vw[a, i], t₁[i])
        Ks[i] += Kw[a, i]
    end
    K = assemble_shear(mesh_nodes, entities, Ks)
    d = zeros(2nu)
    d[free] = K[free, free] \ fload[free]
    for j in 1:4; U[j] = d[free[j]]; end
    for i in 1:4
        Δi = U[i] - (i > 1 ? U[i-1] : 0.0)
        drift[i] = Δi / H[i]
        Vi = Ks[i] * Δi
        for a in 1:n
            Vw[a, i] = Kw[a, i] / Ks[i] * Vi
        end
    end
    return (Vw = Vw, drift = drift)
end

# ---------------- 主程序 ----------------
function main()
    walls = build_walls()

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try
        for dir in (:X, :Y)
            ws = filter(w -> w.dir === dir, walls)
            n = length(ws)
            Wstd = dir === :X ? Wx : Wy
            F = γ .* floor_forces(Wstd) .* 1e3
            V = γ .* Wstd .* 1e3

            V0 = zeros(n, 4)
            for i in 1:4
                Lsum = sum(w.L[i] for w in ws)
                for a in 1:n
                    V0[a, i] = V[i] * ws[a].L[i] / Lsum
                end
            end
            sh = solve_fem(ws, dir, F, V0)

            handV = zeros(n, 4); handDrift = zeros(4)
            for i in 1:4
                hg = hand_group(V[i], ws[1].L[i], ws[2].L[i], H[i], t₁[i])
                handV[:, i] = hg.V
                handDrift[i] = hg.Δh
            end

            println("\n方向 ", dir)
            @printf("  %-5s %-10s %12s %12s %11s %11s %9s %6s\n",
                    "层", "墙", "V_手算(kN)", "V_FEM(kN)", "q(N/m)", "V_hw", "利用率", "判定")
            for i in 1:4
                vlim = min(Vhw[i], Vhwb[i])
                for a in 1:n
                    q = sh.Vw[a, i] / ws[a].L[i]
                    @printf("  %-5s %-10s %12.1f %12.1f %11.0f %11.0f %8.1f%% %6s\n",
                            "$(i)层", ws[a].name, handV[a, i]/1e3, sh.Vw[a, i]/1e3,
                            q, vlim, q/vlim*100, q <= vlim ? "满足" : "不满足")
                end
            end
            @printf("\n  层间位移：\n")
            @printf("  %-5s %10s %14s %14s %10s\n", "层", "V(kN)", "Δ/h 手算", "Δ/h FEM", "相对差")
            for i in 1:4
                rel = abs(sh.drift[i] - handDrift[i]) / max(abs(handDrift[i]), 1e-30)
                @printf("  %-5s %10.1f %14.3e %14.3e %10.2e\n",
                        "$(i)层", V[i]/1e3, handDrift[i], sh.drift[i], rel)
            end

            println("\n  层抗侧刚度（JGJ/T 421 8.1.5）：")
            @printf("  %-5s %-10s %3s %9s %10s %10s %10s %11s\n",
                    "层", "墙", "n", "b(mm)", "Δ1(mm)", "Δ2(mm)", "Δ3(mm)", "K(MN/m)")
            for i in 1:4
                Ksum = 0.0
                for a in 1:n
                    sc = stiffness_components(ws[a].L[i], H[i], handV[a, i], t₁[i])
                    Ksum += sc.K
                    @printf("  %-5s %-10s %3d %9.1f %10.4f %10.4f %10.4f %11.1f\n",
                            "$(i)层", ws[a].name, sc.n, sc.b,
                            sc.Δ1, sc.Δ2, sc.Δ3, sc.K/1e6)
                end
                @printf("  %-5s %-10s %3s %9s %10s %10s %10s %11.1f\n",
                        "$(i)层", "合计", "", "", "", "", "", Ksum/1e6)
            end
        end
    finally
        gmsh.finalize()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
