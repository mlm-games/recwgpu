pub(crate) const PART_2: [[u8; 16]; 64] = [
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
    [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1],
    [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1],
    [0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0],
    [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
    [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1],
    [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
    [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0],
    [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0],
    [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
    [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0],
    [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0],
    [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0],
    [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1],
    [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1],
    [0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0],
    [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
    [0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1],
    [0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1],
    [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0],
    [0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1],
    [0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0],
    [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0],
    [0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1],
    [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1],
    [0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1],
    [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1],
];

pub(crate) const PART_3: [[u8; 16]; 64] = [
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 1, 2, 2, 2, 2],
    [0, 0, 0, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 2, 0, 0, 1, 2, 2, 1, 1, 2, 2, 1, 1],
    [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2],
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 2],
    [0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2],
    [0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2],
    [0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2],
    [0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2, 1, 2, 2, 2],
    [0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0, 2, 2, 2, 0],
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2],
    [0, 1, 1, 1, 0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0],
    [0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2],
    [0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1],
    [0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2, 0, 2, 2, 2],
    [0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2],
    [0, 0, 0, 0, 1, 1, 0, 0, 2, 2, 1, 0, 2, 2, 1, 0],
    [0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1, 0, 0, 0, 0],
    [0, 0, 1, 2, 0, 0, 1, 2, 1, 1, 2, 2, 2, 2, 2, 2],
    [0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1],
    [0, 0, 2, 2, 1, 1, 0, 2, 1, 1, 0, 2, 0, 0, 2, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 2, 0, 0, 2, 2, 2, 2, 2],
    [0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1],
    [0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 1, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 2, 2, 2],
    [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 2, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 2, 0, 0, 2, 2, 0, 2, 2, 2],
    [0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0],
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0],
    [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
    [0, 1, 2, 0, 2, 0, 1, 2, 1, 2, 0, 1, 0, 1, 2, 0],
    [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 0, 0, 1, 1],
    [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1],
    [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1],
    [0, 0, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2, 1, 1, 2, 2],
    [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 1, 1],
    [0, 2, 2, 0, 1, 2, 2, 1, 0, 2, 2, 0, 1, 2, 2, 1],
    [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 1, 0, 1],
    [0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2],
    [0, 2, 2, 2, 0, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 1],
    [0, 0, 0, 2, 1, 1, 1, 2, 0, 0, 0, 2, 1, 1, 1, 2],
    [0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2],
    [0, 2, 2, 2, 0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2],
    [0, 0, 0, 2, 1, 1, 1, 2, 1, 1, 1, 2, 0, 0, 0, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2],
    [0, 0, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2],
    [0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1],
    [0, 2, 2, 2, 1, 2, 2, 2, 0, 2, 2, 2, 1, 2, 2, 2],
    [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 1, 1, 1, 2, 0, 1, 1, 2, 2, 0, 1, 2, 2, 2, 0],
];

pub(crate) const ANCHOR_2_SUBSET_2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];

pub(crate) const ANCHOR_3_SUBSET_2: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];

pub(crate) const ANCHOR_3_SUBSET_3: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

const WEIGHT_2: [u32; 4] = [0, 21, 43, 64];
const WEIGHT_3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const WEIGHT_4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

pub(crate) struct BitReader<'a> {
    bytes: &'a [u8],
    pos: u32,
}

impl<'a> BitReader<'a> {
    pub(crate) fn at(bytes: &'a [u8], pos: u32) -> Self {
        Self { bytes, pos }
    }

    pub(crate) fn read(&mut self, n: u32) -> u32 {
        let mut out: u32 = 0;
        for i in 0..n {
            let bit_pos = self.pos + i;
            let byte = (bit_pos / 8) as usize;
            if byte >= self.bytes.len() {
                break;
            }
            let b = (self.bytes[byte] >> (bit_pos & 7)) & 1;
            out |= (b as u32) << i;
        }
        self.pos += n;
        out
    }
}

struct ModeInfo {
    subsets: usize,
    partition_bits: u32,
    rotation_bits: u32,
    idx_sel_bits: u32,
    colour_bits: u32,
    alpha_bits: u32,
    p_bits: usize,
    p_bits_shared: bool,
    idx_bits: u32,
    idx2_bits: u32,
}

const MODES: [ModeInfo; 8] = [
    ModeInfo {
        subsets: 3,
        partition_bits: 4,
        rotation_bits: 0,
        idx_sel_bits: 0,
        colour_bits: 4,
        alpha_bits: 0,
        p_bits: 6,
        p_bits_shared: false,
        idx_bits: 3,
        idx2_bits: 0,
    },
    ModeInfo {
        subsets: 2,
        partition_bits: 6,
        rotation_bits: 0,
        idx_sel_bits: 0,
        colour_bits: 6,
        alpha_bits: 0,
        p_bits: 2,
        p_bits_shared: true,
        idx_bits: 3,
        idx2_bits: 0,
    },
    ModeInfo {
        subsets: 3,
        partition_bits: 6,
        rotation_bits: 0,
        idx_sel_bits: 0,
        colour_bits: 5,
        alpha_bits: 0,
        p_bits: 0,
        p_bits_shared: false,
        idx_bits: 2,
        idx2_bits: 0,
    },
    ModeInfo {
        subsets: 2,
        partition_bits: 6,
        rotation_bits: 0,
        idx_sel_bits: 0,
        colour_bits: 7,
        alpha_bits: 0,
        p_bits: 4,
        p_bits_shared: false,
        idx_bits: 2,
        idx2_bits: 0,
    },
    ModeInfo {
        subsets: 1,
        partition_bits: 0,
        rotation_bits: 2,
        idx_sel_bits: 1,
        colour_bits: 5,
        alpha_bits: 6,
        p_bits: 0,
        p_bits_shared: false,
        idx_bits: 2,
        idx2_bits: 3,
    },
    ModeInfo {
        subsets: 1,
        partition_bits: 0,
        rotation_bits: 2,
        idx_sel_bits: 0,
        colour_bits: 7,
        alpha_bits: 8,
        p_bits: 0,
        p_bits_shared: false,
        idx_bits: 2,
        idx2_bits: 2,
    },
    ModeInfo {
        subsets: 1,
        partition_bits: 0,
        rotation_bits: 0,
        idx_sel_bits: 0,
        colour_bits: 7,
        alpha_bits: 7,
        p_bits: 2,
        p_bits_shared: false,
        idx_bits: 4,
        idx2_bits: 0,
    },
    ModeInfo {
        subsets: 2,
        partition_bits: 6,
        rotation_bits: 0,
        idx_sel_bits: 0,
        colour_bits: 5,
        alpha_bits: 5,
        p_bits: 4,
        p_bits_shared: false,
        idx_bits: 2,
        idx2_bits: 0,
    },
];

fn expand_to_8(value: u32, bits: u32, p_bit: Option<u32>) -> u8 {
    let (v, total) = match p_bit {
        Some(pb) => ((value << 1) | (pb & 1), bits + 1),
        None => (value, bits),
    };
    if total >= 8 {
        return v as u8;
    }
    let high = (v << (8 - total)) as u8;
    high | (high >> total)
}

fn interpolate(e0: u8, e1: u8, idx: u32, idx_bits: u32) -> u8 {
    let w = match idx_bits {
        2 => WEIGHT_2[idx as usize],
        3 => WEIGHT_3[idx as usize],
        _ => WEIGHT_4[idx as usize],
    };
    (((64 - w) * e0 as u32 + w * e1 as u32 + 32) >> 6) as u8
}

fn anchor_index(subsets: usize, partition: u32, subset: usize) -> u32 {
    if subset == 0 {
        return 0;
    }
    if subsets == 2 {
        ANCHOR_2_SUBSET_2[partition as usize] as u32
    } else if subset == 1 {
        ANCHOR_3_SUBSET_2[partition as usize] as u32
    } else {
        ANCHOR_3_SUBSET_3[partition as usize] as u32
    }
}

fn partition_of(mi: &ModeInfo, partition: u32, pixel: u32) -> usize {
    match mi.subsets {
        1 => 0,
        2 => PART_2[partition as usize][pixel as usize] as usize,
        _ => PART_3[partition as usize][pixel as usize] as usize,
    }
}

fn decode_block(block: &[u8]) -> [[u8; 4]; 16] {
    let mut br = BitReader {
        bytes: block,
        pos: 0,
    };
    let mut mode: u32 = 8;
    for m in 0..8u32 {
        if br.read(1) == 1 {
            mode = m;
            break;
        }
    }
    if mode >= 8 {
        return [[0, 0, 0, 0]; 16];
    }
    let mi = &MODES[mode as usize];
    let partition = if mi.partition_bits > 0 {
        br.read(mi.partition_bits)
    } else {
        0
    };
    let rotation = if mi.rotation_bits > 0 {
        br.read(mi.rotation_bits)
    } else {
        0
    };
    let idx_sel = if mi.idx_sel_bits > 0 {
        br.read(mi.idx_sel_bits)
    } else {
        0
    };
    let n_endpoints = mi.subsets * 2;
    let mut raw = [[0u32; 6]; 4];
    for ch in 0..3 {
        for slot in raw[ch][..n_endpoints].iter_mut() {
            *slot = br.read(mi.colour_bits);
        }
    }
    if mi.alpha_bits > 0 {
        for slot in raw[3][..n_endpoints].iter_mut() {
            *slot = br.read(mi.alpha_bits);
        }
    }
    let mut p_bits = [0u32; 6];
    for slot in p_bits[..mi.p_bits].iter_mut() {
        *slot = br.read(1);
    }
    let mut endpoints = [[[0u8; 4]; 2]; 3];
    for s in 0..mi.subsets {
        let i0 = s * 2;
        let i1 = s * 2 + 1;
        let (p0, p1): (Option<u32>, Option<u32>) = if mi.p_bits == 0 {
            (None, None)
        } else if mi.p_bits_shared {
            (Some(p_bits[s]), Some(p_bits[s]))
        } else {
            (Some(p_bits[i0]), Some(p_bits[i1]))
        };
        for ch in 0..3 {
            endpoints[s][0][ch] = expand_to_8(raw[ch][i0], mi.colour_bits, p0);
            endpoints[s][1][ch] = expand_to_8(raw[ch][i1], mi.colour_bits, p1);
        }
        if mi.alpha_bits > 0 {
            endpoints[s][0][3] = expand_to_8(raw[3][i0], mi.alpha_bits, p0);
            endpoints[s][1][3] = expand_to_8(raw[3][i1], mi.alpha_bits, p1);
        } else {
            endpoints[s][0][3] = 255;
            endpoints[s][1][3] = 255;
        }
    }
    let mut idx_primary = [0u32; 16];
    for px in 0..16usize {
        let s = partition_of(mi, partition, px as u32);
        let anchor = anchor_index(mi.subsets, partition, s);
        let nbits = if px as u32 == anchor {
            mi.idx_bits - 1
        } else {
            mi.idx_bits
        };
        idx_primary[px] = br.read(nbits);
    }
    let mut idx_secondary = [0u32; 16];
    if mi.idx2_bits > 0 {
        for px in 0..16usize {
            let nbits = if px == 0 {
                mi.idx2_bits - 1
            } else {
                mi.idx2_bits
            };
            idx_secondary[px] = br.read(nbits);
        }
    }
    let mut out = [[0u8; 4]; 16];
    for px in 0..16usize {
        let s = partition_of(mi, partition, px as u32);
        let e0 = endpoints[s][0];
        let e1 = endpoints[s][1];
        let (colour_idx, colour_bits, alpha_idx, alpha_bits) = if mode == 4 {
            if idx_sel == 0 {
                (idx_primary[px], 2, idx_secondary[px], 3)
            } else {
                (idx_secondary[px], 3, idx_primary[px], 2)
            }
        } else if mode == 5 {
            (idx_primary[px], 2, idx_secondary[px], 2)
        } else {
            (idx_primary[px], mi.idx_bits, idx_primary[px], mi.idx_bits)
        };
        let mut rgba = [
            interpolate(e0[0], e1[0], colour_idx, colour_bits),
            interpolate(e0[1], e1[1], colour_idx, colour_bits),
            interpolate(e0[2], e1[2], colour_idx, colour_bits),
            interpolate(e0[3], e1[3], alpha_idx, alpha_bits),
        ];
        match rotation {
            1 => rgba.swap(0, 3),
            2 => rgba.swap(1, 3),
            3 => rgba.swap(2, 3),
            _ => {}
        }
        out[px] = rgba;
    }
    out
}

pub fn decode_bc7_texel(block: &[u8], tx: u32, ty: u32) -> [f32; 4] {
    if block.len() < 16 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let px = decode_block(&block[..16])[(ty * 4 + tx) as usize];
    [
        px[0] as f32 / 255.0,
        px[1] as f32 / 255.0,
        px[2] as f32 / 255.0,
        px[3] as f32 / 255.0,
    ]
}
