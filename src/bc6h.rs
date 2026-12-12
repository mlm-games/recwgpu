use crate::bc7::{ANCHOR_2_SUBSET_2, PART_2};

const WEIGHT_3: [i64; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const WEIGHT_4: [i64; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

#[derive(Clone, Copy)]
struct FieldBit {
    channel: u8,
    endpoint: u8,
    dest_bit: u8,
}

const fn fb(channel: u8, endpoint: u8, dest_bit: u8) -> FieldBit {
    FieldBit { channel, endpoint, dest_bit }
}

struct ModeInfo {
    subsets: usize,
    prec: [u32; 3],
    delta: [u32; 3],
    fields: &'static [FieldBit],
    idx_bits: u32,
}

const M0_FIELDS: &[FieldBit] = &[
    fb(1,2,4), fb(2,2,4), fb(2,3,4),
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),fb(0,0,8),fb(0,0,9),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),fb(1,0,8),fb(1,0,9),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),fb(2,0,8),fb(2,0,9),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),
    fb(1,3,4),
    fb(1,2,0),fb(1,2,1),fb(1,2,2),fb(1,2,3),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),
    fb(2,3,0),
    fb(1,3,0),fb(1,3,1),fb(1,3,2),fb(1,3,3),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),
    fb(2,3,1),
    fb(2,2,0),fb(2,2,1),fb(2,2,2),fb(2,2,3),
    fb(0,2,0),fb(0,2,1),fb(0,2,2),fb(0,2,3),fb(0,2,4),
    fb(2,3,2),
    fb(0,3,0),fb(0,3,1),fb(0,3,2),fb(0,3,3),fb(0,3,4),
    fb(2,3,3),
];

const M1_FIELDS: &[FieldBit] = &[
    fb(1,2,5), fb(1,3,4), fb(1,3,5),
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),
    fb(2,3,0), fb(2,3,1),
    fb(2,2,4),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),
    fb(2,2,5), fb(2,3,2), fb(1,2,4),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),
    fb(2,3,3), fb(2,3,5), fb(2,3,4),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),fb(0,1,5),
    fb(1,2,0),fb(1,2,1),fb(1,2,2),fb(1,2,3),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),fb(1,1,5),
    fb(1,3,0),fb(1,3,1),fb(1,3,2),fb(1,3,3),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),fb(2,1,5),
    fb(2,2,0),fb(2,2,1),fb(2,2,2),fb(2,2,3),
    fb(0,2,0),fb(0,2,1),fb(0,2,2),fb(0,2,3),fb(0,2,4),fb(0,2,5),
    fb(0,3,0),fb(0,3,1),fb(0,3,2),fb(0,3,3),fb(0,3,4),fb(0,3,5),
];

const M2_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),fb(0,0,8),fb(0,0,9),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),fb(1,0,8),fb(1,0,9),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),fb(2,0,8),fb(2,0,9),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),
    fb(0,0,10),
    fb(1,2,0),fb(1,2,1),fb(1,2,2),fb(1,2,3),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),
    fb(1,0,10),
    fb(2,3,0),
    fb(1,3,0),fb(1,3,1),fb(1,3,2),fb(1,3,3),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),
    fb(2,0,10),
    fb(2,3,1),
    fb(2,2,0),fb(2,2,1),fb(2,2,2),fb(2,2,3),
    fb(0,2,0),fb(0,2,1),fb(0,2,2),fb(0,2,3),fb(0,2,4),
    fb(2,3,2),
    fb(0,3,0),fb(0,3,1),fb(0,3,2),fb(0,3,3),fb(0,3,4),
    fb(2,3,3),
];

const M3_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),fb(0,0,8),fb(0,0,9),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),fb(1,0,8),fb(1,0,9),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),fb(2,0,8),fb(2,0,9),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),
    fb(0,0,10),
    fb(1,3,4),
    fb(1,2,0),fb(1,2,1),fb(1,2,2),fb(1,2,3),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),
    fb(1,0,10),
    fb(1,3,0),fb(1,3,1),fb(1,3,2),fb(1,3,3),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),
    fb(2,0,10),
    fb(2,3,1),
    fb(2,2,0),fb(2,2,1),fb(2,2,2),fb(2,2,3),
    fb(0,2,0),fb(0,2,1),fb(0,2,2),fb(0,2,3),
    fb(2,3,0), fb(2,3,2),
    fb(0,3,0),fb(0,3,1),fb(0,3,2),fb(0,3,3),
    fb(1,2,4),
    fb(2,3,3),
];

const M4_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),fb(0,0,8),fb(0,0,9),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),fb(1,0,8),fb(1,0,9),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),fb(2,0,8),fb(2,0,9),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),
    fb(0,0,10),
    fb(2,2,4),
    fb(1,2,0),fb(1,2,1),fb(1,2,2),fb(1,2,3),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),
    fb(1,0,10),
    fb(2,3,0),
    fb(1,3,0),fb(1,3,1),fb(1,3,2),fb(1,3,3),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),
    fb(2,0,10),
    fb(2,2,0),fb(2,2,1),fb(2,2,2),fb(2,2,3),
    fb(0,2,0),fb(0,2,1),fb(0,2,2),fb(0,2,3),
    fb(2,3,1), fb(2,3,2),
    fb(0,3,0),fb(0,3,1),fb(0,3,2),fb(0,3,3),
    fb(2,3,4),
    fb(2,3,3),
];

const M5_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),fb(0,0,8),
    fb(2,2,4),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),fb(1,0,8),
    fb(1,2,4),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),fb(2,0,8),
    fb(2,3,4),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),
    fb(1,3,4),
    fb(1,2,0),fb(1,2,1),fb(1,2,2),fb(1,2,3),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),
    fb(2,3,0),
    fb(1,3,0),fb(1,3,1),fb(1,3,2),fb(1,3,3),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),
    fb(2,3,1),
    fb(2,2,0),fb(2,2,1),fb(2,2,2),fb(2,2,3),
    fb(0,2,0),fb(0,2,1),fb(0,2,2),fb(0,2,3),fb(0,2,4),
    fb(2,3,2),
    fb(0,3,0),fb(0,3,1),fb(0,3,2),fb(0,3,3),fb(0,3,4),
    fb(2,3,3),
];

const M6_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),
    fb(1,3,4), fb(2,2,4),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),
    fb(2,3,2), fb(1,2,4),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),
    fb(2,3,3), fb(2,3,4),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),fb(0,1,5),
    fb(1,2,0),fb(1,2,1),fb(1,2,2),fb(1,2,3),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),
    fb(2,3,0),
    fb(1,3,0),fb(1,3,1),fb(1,3,2),fb(1,3,3),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),
    fb(2,3,1),
    fb(2,2,0),fb(2,2,1),fb(2,2,2),fb(2,2,3),
    fb(0,2,0),fb(0,2,1),fb(0,2,2),fb(0,2,3),fb(0,2,4),fb(0,2,5),
    fb(0,3,0),fb(0,3,1),fb(0,3,2),fb(0,3,3),fb(0,3,4),fb(0,3,5),
];

const M7_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),
    fb(2,3,0), fb(2,2,4),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),
    fb(1,2,5), fb(1,2,4),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),
    fb(1,3,5), fb(2,3,4),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),
    fb(1,3,4),
    fb(1,2,0),fb(1,2,1),fb(1,2,2),fb(1,2,3),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),fb(1,1,5),
    fb(1,3,0),fb(1,3,1),fb(1,3,2),fb(1,3,3),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),
    fb(2,3,1),
    fb(2,2,0),fb(2,2,1),fb(2,2,2),fb(2,2,3),
    fb(0,2,0),fb(0,2,1),fb(0,2,2),fb(0,2,3),fb(0,2,4),
    fb(2,3,2),
    fb(0,3,0),fb(0,3,1),fb(0,3,2),fb(0,3,3),fb(0,3,4),
    fb(2,3,3),
];

const M8_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),
    fb(2,3,1), fb(2,2,4),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),
    fb(2,2,5), fb(1,2,4),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),
    fb(2,3,5), fb(2,3,4),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),
    fb(1,3,4),
    fb(1,2,0),fb(1,2,1),fb(1,2,2),fb(1,2,3),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),
    fb(2,3,0),
    fb(1,3,0),fb(1,3,1),fb(1,3,2),fb(1,3,3),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),
    fb(2,1,5),
    fb(2,2,0),fb(2,2,1),fb(2,2,2),fb(2,2,3),
    fb(0,2,0),fb(0,2,1),fb(0,2,2),fb(0,2,3),fb(0,2,4),
    fb(2,3,2),
    fb(0,3,0),fb(0,3,1),fb(0,3,2),fb(0,3,3),fb(0,3,4),
    fb(2,3,3),
];

const M9_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),
    fb(1,3,4), fb(2,3,0), fb(2,3,1), fb(2,2,4),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),
    fb(1,2,5), fb(2,2,5), fb(2,3,2), fb(1,2,4),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),
    fb(1,3,5), fb(2,3,3), fb(2,3,5), fb(2,3,4),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),fb(0,1,5),
    fb(1,2,0),fb(1,2,1),fb(1,2,2),fb(1,2,3),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),fb(1,1,5),
    fb(1,3,0),fb(1,3,1),fb(1,3,2),fb(1,3,3),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),fb(2,1,5),
    fb(2,2,0),fb(2,2,1),fb(2,2,2),fb(2,2,3),
    fb(0,2,0),fb(0,2,1),fb(0,2,2),fb(0,2,3),fb(0,2,4),fb(0,2,5),
    fb(0,3,0),fb(0,3,1),fb(0,3,2),fb(0,3,3),fb(0,3,4),fb(0,3,5),
];

const M10_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),fb(0,0,8),fb(0,0,9),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),fb(1,0,8),fb(1,0,9),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),fb(2,0,8),fb(2,0,9),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),fb(0,1,5),fb(0,1,6),fb(0,1,7),fb(0,1,8),fb(0,1,9),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),fb(1,1,5),fb(1,1,6),fb(1,1,7),fb(1,1,8),fb(1,1,9),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),fb(2,1,5),fb(2,1,6),fb(2,1,7),fb(2,1,8),fb(2,1,9),
];

const M11_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),fb(0,0,8),fb(0,0,9),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),fb(1,0,8),fb(1,0,9),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),fb(2,0,8),fb(2,0,9),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),fb(0,1,5),fb(0,1,6),fb(0,1,7),fb(0,1,8),
    fb(0,0,10),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),fb(1,1,5),fb(1,1,6),fb(1,1,7),fb(1,1,8),
    fb(1,0,10),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),fb(2,1,5),fb(2,1,6),fb(2,1,7),fb(2,1,8),
    fb(2,0,10),
];

const M12_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),fb(0,0,8),fb(0,0,9),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),fb(1,0,8),fb(1,0,9),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),fb(2,0,8),fb(2,0,9),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),fb(0,1,4),fb(0,1,5),fb(0,1,6),fb(0,1,7),
    fb(0,0,11), fb(0,0,10),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),fb(1,1,4),fb(1,1,5),fb(1,1,6),fb(1,1,7),
    fb(1,0,11), fb(1,0,10),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),fb(2,1,4),fb(2,1,5),fb(2,1,6),fb(2,1,7),
    fb(2,0,11), fb(2,0,10),
];

const M13_FIELDS: &[FieldBit] = &[
    fb(0,0,0),fb(0,0,1),fb(0,0,2),fb(0,0,3),fb(0,0,4),fb(0,0,5),fb(0,0,6),fb(0,0,7),fb(0,0,8),fb(0,0,9),
    fb(1,0,0),fb(1,0,1),fb(1,0,2),fb(1,0,3),fb(1,0,4),fb(1,0,5),fb(1,0,6),fb(1,0,7),fb(1,0,8),fb(1,0,9),
    fb(2,0,0),fb(2,0,1),fb(2,0,2),fb(2,0,3),fb(2,0,4),fb(2,0,5),fb(2,0,6),fb(2,0,7),fb(2,0,8),fb(2,0,9),
    fb(0,1,0),fb(0,1,1),fb(0,1,2),fb(0,1,3),
    fb(0,0,15),fb(0,0,14),fb(0,0,13),fb(0,0,12),fb(0,0,11),fb(0,0,10),
    fb(1,1,0),fb(1,1,1),fb(1,1,2),fb(1,1,3),
    fb(1,0,15),fb(1,0,14),fb(1,0,13),fb(1,0,12),fb(1,0,11),fb(1,0,10),
    fb(2,1,0),fb(2,1,1),fb(2,1,2),fb(2,1,3),
    fb(2,0,15),fb(2,0,14),fb(2,0,13),fb(2,0,12),fb(2,0,11),fb(2,0,10),
];

fn mode_info(mode: u32) -> Option<ModeInfo> {
    Some(match mode {
        0 => ModeInfo { subsets: 2, prec: [10, 10, 10], delta: [5, 5, 5], fields: M0_FIELDS, idx_bits: 3 },
        1 => ModeInfo { subsets: 2, prec: [7, 7, 7], delta: [6, 6, 6], fields: M1_FIELDS, idx_bits: 3 },
        2 => ModeInfo { subsets: 2, prec: [11, 11, 11], delta: [5, 4, 4], fields: M2_FIELDS, idx_bits: 3 },
        3 => ModeInfo { subsets: 2, prec: [11, 11, 11], delta: [4, 5, 4], fields: M3_FIELDS, idx_bits: 3 },
        4 => ModeInfo { subsets: 2, prec: [11, 11, 11], delta: [4, 4, 5], fields: M4_FIELDS, idx_bits: 3 },
        5 => ModeInfo { subsets: 2, prec: [9, 9, 9], delta: [5, 5, 5], fields: M5_FIELDS, idx_bits: 3 },
        6 => ModeInfo { subsets: 2, prec: [8, 8, 8], delta: [6, 5, 5], fields: M6_FIELDS, idx_bits: 3 },
        7 => ModeInfo { subsets: 2, prec: [8, 8, 8], delta: [5, 6, 5], fields: M7_FIELDS, idx_bits: 3 },
        8 => ModeInfo { subsets: 2, prec: [8, 8, 8], delta: [5, 5, 6], fields: M8_FIELDS, idx_bits: 3 },
        9 => ModeInfo { subsets: 2, prec: [6, 6, 6], delta: [0, 0, 0], fields: M9_FIELDS, idx_bits: 3 },
        10 => ModeInfo { subsets: 1, prec: [10, 10, 10], delta: [0, 0, 0], fields: M10_FIELDS, idx_bits: 4 },
        11 => ModeInfo { subsets: 1, prec: [11, 11, 11], delta: [9, 9, 9], fields: M11_FIELDS, idx_bits: 4 },
        12 => ModeInfo { subsets: 1, prec: [12, 12, 12], delta: [8, 8, 8], fields: M12_FIELDS, idx_bits: 4 },
        13 => ModeInfo { subsets: 1, prec: [16, 16, 16], delta: [4, 4, 4], fields: M13_FIELDS, idx_bits: 4 },
        _ => return None,
    })
}

fn decode_mode_prefix(first: u8) -> (u32, Option<u32>) {
    let lo2 = (first & 0x03) as u32;
    let hi3 = ((first >> 2) & 0x07) as u32;
    let prefix5 = lo2 | (hi3 << 2);
    match prefix5 {
        0b00010 => (5, Some(2)),
        0b00110 => (5, Some(3)),
        0b01010 => (5, Some(4)),
        0b01110 => (5, Some(5)),
        0b10010 => (5, Some(6)),
        0b10110 => (5, Some(7)),
        0b11010 => (5, Some(8)),
        0b11110 => (5, Some(9)),
        0b00011 => (5, Some(10)),
        0b00111 => (5, Some(11)),
        0b01011 => (5, Some(12)),
        0b01111 => (5, Some(13)),
        0b10011 | 0b10111 | 0b11011 | 0b11111 => (5, None),
        _ => {
            if lo2 == 0b00 {
                (2, Some(0))
            } else if lo2 == 0b01 {
                (2, Some(1))
            } else {
                (5, None)
            }
        }
    }
}

fn sign_extend(value: i32, bits: u32) -> i32 {
    if bits == 0 {
        return value;
    }
    let mask = (1i32 << bits) - 1;
    let v = value & mask;
    if v & (1i32 << (bits - 1)) != 0 { v | !mask } else { v }
}

fn unquantize(comp: i32, bits: u32, signed: bool) -> i32 {
    if !signed {
        if bits >= 15 {
            return comp;
        }
        if comp == 0 {
            return 0;
        }
        if comp == ((1i32 << bits) - 1) {
            return 0xffff;
        }
        ((comp << 16) + 0x8000) >> bits
    } else {
        if bits >= 16 {
            return comp;
        }
        let neg = comp < 0;
        let c = if neg { -comp } else { comp };
        let unq = if c == 0 {
            0
        } else if c >= ((1i32 << (bits - 1)) - 1) {
            0x7fff
        } else {
            ((c << 15) + 0x4000) >> (bits - 1)
        };
        if neg { -unq } else { unq }
    }
}

fn finish_unquantize(comp: i32, signed: bool) -> u16 {
    if !signed {
        ((comp.max(0) as u32 * 31) >> 6) as u16
    } else if comp < 0 {
        (1u16 << 15) | (((-comp) as u32 * 31) >> 5) as u16
    } else {
        ((comp as u32 * 31) >> 5) as u16
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    pos: u32,
}

impl<'a> BitReader<'a> {
    fn read(&mut self, n: u32) -> u32 {
        let mut out: u32 = 0;
        for i in 0..n {
            let bit_pos = self.pos + i;
            let byte = (bit_pos / 8) as usize;
            if byte >= self.bytes.len() {
                break;
            }
            out |= (((self.bytes[byte] >> (bit_pos & 7)) & 1) as u32) << i;
        }
        self.pos += n;
        out
    }
}

fn decode_block(block: &[u8], signed: bool) -> [[u16; 4]; 16] {
    let (prefix_bits, mode) = decode_mode_prefix(block[0]);
    let Some(mode) = mode else {
        return [[0, 0, 0, 0x3c00]; 16];
    };
    let Some(mi) = mode_info(mode) else {
        return [[0, 0, 0, 0x3c00]; 16];
    };
    let mut br = BitReader { bytes: block, pos: prefix_bits };
    let mut raw = [[0i32; 4]; 3];
    for f in mi.fields.iter() {
        let bit = br.read(1);
        raw[f.channel as usize][f.endpoint as usize] |= (bit as i32) << f.dest_bit;
    }
    let partition = if mi.subsets == 2 { br.read(5) as usize } else { 0 };
    let endpoint_count = mi.subsets * 2;
    for ch in 0..3 {
        if signed {
            raw[ch][0] = sign_extend(raw[ch][0], mi.prec[ch]);
        }
        for slot in raw[ch].iter_mut().take(endpoint_count).skip(1) {
            if mi.delta[ch] != 0 {
                *slot = sign_extend(*slot, mi.delta[ch]);
            } else if signed {
                *slot = sign_extend(*slot, mi.prec[ch]);
            }
        }
        if mi.delta[ch] != 0 {
            let mask: i32 = (1i32 << mi.prec[ch]) - 1;
            let w = raw[ch][0];
            for slot in raw[ch].iter_mut().take(endpoint_count).skip(1) {
                let v = w.wrapping_add(*slot) & mask;
                *slot = if signed { sign_extend(v, mi.prec[ch]) } else { v };
            }
        }
    }
    let mut endpoints = [[0i32; 4]; 3];
    for ch in 0..3 {
        for ep in 0..endpoint_count {
            endpoints[ch][ep] = unquantize(raw[ch][ep], mi.prec[ch], signed);
        }
    }
    let mut idx = [0u32; 16];
    for px in 0..16usize {
        let s = if mi.subsets == 2 { PART_2[partition][px] as usize } else { 0 };
        let is_anchor = if mi.subsets == 2 {
            if s == 0 { px == 0 } else { px as u32 == ANCHOR_2_SUBSET_2[partition] as u32 }
        } else {
            px == 0
        };
        let nbits = if is_anchor { mi.idx_bits - 1 } else { mi.idx_bits };
        idx[px] = br.read(nbits);
    }
    let weights: &[i64] = if mi.idx_bits == 3 { &WEIGHT_3 } else { &WEIGHT_4 };
    let mut out = [[0u16; 4]; 16];
    for px in 0..16usize {
        let s = if mi.subsets == 2 { PART_2[partition][px] as usize } else { 0 };
        let i0 = s * 2;
        let i1 = s * 2 + 1;
        let w = weights[idx[px] as usize];
        for ch in 0..3 {
            let a = endpoints[ch][i0] as i64;
            let b = endpoints[ch][i1] as i64;
            let v = ((a * (64 - w) + b * w + 32) >> 6) as i32;
            out[px][ch] = finish_unquantize(v, signed);
        }
        out[px][3] = 0x3c00;
    }
    out
}

pub fn decode_bc6h_texel(block: &[u8], tx: u32, ty: u32, signed: bool) -> [f32; 4] {
    if block.len() < 16 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let px = decode_block(&block[..16], signed)[(ty * 4 + tx) as usize];
    [
        crate::interp::half_to_f32(px[0]),
        crate::interp::half_to_f32(px[1]),
        crate::interp::half_to_f32(px[2]),
        crate::interp::half_to_f32(px[3]),
    ]
}
