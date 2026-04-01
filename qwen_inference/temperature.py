import colour

illuminant_names = ["D65", "A", "FL11", "D50", "D75"]

for name in illuminant_names:
    sd = colour.SDS_ILLUMINANTS[name]

    XYZ = colour.sd_to_XYZ(sd)

    uv = colour.UCS_to_uv(colour.XYZ_to_UCS(XYZ))
    CCT, D_uv = colour.uv_to_CCT(uv, method="Ohno 2013")

    print(f"{name:>5s}: CCT = {CCT:,.0f} K  (Δuv = {D_uv:.6f})")