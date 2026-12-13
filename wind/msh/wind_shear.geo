// ============================================================
// wind_shear.geo
// 组级 / 逐线 剪切层模型共用的一条竖直线网格
//   5 个节点：z = 0, 3.3, 6.6, 9.9, 13.25 m
//   4 个 Seg2 单元（每层 1 个）
//   物理组：Ω1..Ω4（各层梁单元）、Γf（楼层点）
//
// 生成：
//   gmsh -1 msh/wind_shear.geo -o msh/wind_shear.msh
//
// 说明：组级和逐线程序都用这一条线；区别在 K_i 的算法
//       （组级 K_e+K_i，逐线 ΣK_w），不在网格。
// ============================================================

h1 = 3.30;
h2 = 3.30;
h3 = 3.30;
h4 = 3.35;

Point(1) = {0, 0, 0};
Point(2) = {0, 0, h1};
Point(3) = {0, 0, h1+h2};
Point(4) = {0, 0, h1+h2+h3};
Point(5) = {0, 0, h1+h2+h3+h4};

Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 5};

Transfinite Curve{1} = 2;   // 每层 1 个单元
Transfinite Curve{2} = 2;
Transfinite Curve{3} = 2;
Transfinite Curve{4} = 2;

Physical Curve("Ω1") = {1};
Physical Curve("Ω2") = {2};
Physical Curve("Ω3") = {3};
Physical Curve("Ω4") = {4};

Physical Point("Γf") = {2, 3, 4, 5};

Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 4.1;
