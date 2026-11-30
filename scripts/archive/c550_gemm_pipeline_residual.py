"""Matched full-CTA GEMM controls for producer, shared operand and MMA service."""
from pathlib import Path
from c550_grouped_pipeline_98731 import render_grouped

CONTROL = """
// Keep all four output registers opaque to the compiler. The operand issue
// control consumes both 64-bit MMA inputs, including their readiness waits,
// while removing only the actual matrix instruction.
template<class A, class B>
__device__ Acc operand_sink(A a, B b, Acc c) {
    union {Acc value; Vector16 bits;} v;
    v.value = c;
    unsigned r0=v.bits[0], r1=v.bits[1], r2=v.bits[2], r3=v.bits[3];
    asm volatile("" : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3)
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]) : "memory");
    v.bits = Vector16{r0,r1,r2,r3};
    return v.value;
}
"""

def render(source, *, diagnostic_base=3, fast_full_panel=False):
    text = render_grouped(source)
    text = text.replace("template<int Mode>\n__device__ Acc accumulate_bf16",
                        CONTROL+"\ntemplate<int Mode>\n__device__ Acc accumulate_bf16", 1)
    text = text.replace("if constexpr (Mode == MatrixCarry) {", """if constexpr (Mode >= 3) {
        return operand_sink(a, b, sum);
    } else if constexpr (Mode == MatrixCarry) {""", 1)
    text = text.replace("bool PackedK = false>",
                        f"bool PackedK = false, bool FastFullPanel = {str(fast_full_panel).lower()}, int AddressReuse = 0, int PhysicalPitch = 0>")
    text = text.replace("int LiveRows = -1, int StaticK = 0>",
                        "int LiveRows = -1, int StaticK = 0, bool FastInterior = false, int RowPitch = 0>")
    start = text.index("void fill_panel(")
    end = text.index("\n}", start)
    # Logical bounds and the K-tail predicate still use total_k.
    panel = text[start:end].replace("int first_vector = threadIdx.x)", "int first_vector = threadIdx.x, int runtime_pitch = 0)")
    panel = panel.replace("* StaticK + col", "* (RowPitch < 0 ? runtime_pitch : RowPitch ? RowPitch : StaticK) + col")
    panel = panel.replace("* total_k + col", "* (RowPitch < 0 ? runtime_pitch : RowPitch ? RowPitch : total_k) + col")
    text = text[:start] + panel + text[end:]
    # The ordinary lowering hoists its K-tail predicate. Historical timings
    # retain their original predicate; explicitly enabled controls use the new path.
    condition = "if constexpr (Direct && LiveRows >= 0 && StaticK > 0 && StaticK % 8 == 0) {"
    text = text.replace(condition, """if constexpr (Direct && LiveRows >= 0 && StaticK > 0 &&
                          (StaticK % Width == 0 || (FastInterior && StaticK % 8 == 0))) {""", 1)
    text = text.replace("live_m, StaticK>(", "live_m, StaticK, FastFullPanel, PhysicalPitch>(")
    text = text.replace("live_n, StaticK>(", "live_n, StaticK, FastFullPanel, PhysicalPitch>(")
    text = text.replace("auto load = [&](int trip) {", """auto load = [&](int trip) {
        if constexpr (accumulation_mode == 5) return;
        // Mode 4 retains the real BSM path, its addresses and all CTA waits.
        // Both modes keep the compiler from erasing an unused slot.
        if constexpr (accumulation_mode >= 4) asm volatile("" :: "r"(trip) : "memory");""")
    for ptr, origin, live, extent, tile in (("x", "origin_m", "live_m", "m", "TM"),
                                            ("w", "origin_n", "live_n", "n", "TN")):
        slot = "slot" if ptr == "x" else "slot + rows * TK"
        args = f"{ptr}, {slot}, {origin}, trip * TK, min({extent}, {origin} + {tile}), k"
        text = text.replace(args, f"""{ptr}, {slot}, AddressReuse ? 0 : {origin},
            (AddressReuse == 2 ? trip % Stages : trip) * TK,
            AddressReuse ? min({extent} - {origin}, {tile}) : min({extent}, {origin} + {tile}), k,
            threadIdx.x, dynamic_k""", 1)
    packed = text.index("void consume_packed_fragments")
    before, last = text[:packed], text[packed:]
    start = last.index("            if (row != previous_row) {")
    end = last.index("            const Vector16 bb",start)
    body=last[start:end]
    last = last[:start]+"""            if constexpr (AccumulationMode >= 4) {
                av = Vector16{};
                bv[f % kept] = Vector16{};
            } else {
"""+body+"            }\n"+last[end:]
    result = before + last
    if diagnostic_base != 3:
        for condition in ("Mode >= 3", "accumulation_mode == 5", "accumulation_mode >= 4",
                          "AccumulationMode >= 4"):
            prefix, legacy_code = condition.rsplit(" ", 1)
            result = result.replace(condition, f"{prefix} {diagnostic_base + int(legacy_code) - 3}")
    return result
