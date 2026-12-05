//! Minimal standalone Windows x86-64 PE32+ executable writer.

pub const IMAGE_BASE: u64 = 0x1_4000_0000;
pub const TEXT_RVA: u32 = 0x1000;

const SECT_ALIGN: u32 = 0x1000;
const FILE_ALIGN: u32 = 0x200;
const HEADER_SIZE: u32 = 0x200;

const SCN_TEXT: u32 = 0x6000_0020; // CNT_CODE | MEM_EXECUTE | MEM_READ
const SCN_RDATA: u32 = 0x4000_0040; // CNT_INITIALIZED_DATA | MEM_READ
const SCN_RWDATA: u32 = 0xC000_0040; // CNT_INITIALIZED_DATA | MEM_READ | MEM_WRITE

const IMPORT_COUNT: usize = 16;
const IMPORT_NAMES: [&str; IMPORT_COUNT] = [
    "ExitProcess",
    "GetStdHandle",
    "WriteFile",
    "QueryPerformanceCounter",
    "QueryPerformanceFrequency",
    "GetProcessHeap",
    "HeapAlloc",
    "HeapFree",
    "LoadLibraryA",
    "GetProcAddress",
    "CreateThread",
    "CreateEventA",
    "SetEvent",
    "WaitForMultipleObjects",
    "GetSystemInfo",
    "CloseHandle",
];

const DESC_SIZE: usize = 40;
const ILT_OFF: usize = DESC_SIZE;
const THUNK_BYTES: usize = (IMPORT_COUNT + 1) * 8;
const IAT_OFF: usize = ILT_OFF + THUNK_BYTES;
const DLL_NAME_OFF: usize = IAT_OFF + THUNK_BYTES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
#[allow(dead_code)]
pub enum Import {
    ExitProcess = 0,
    GetStdHandle = 1,
    WriteFile = 2,
    QueryPerformanceCounter = 3,
    QueryPerformanceFrequency = 4,
    GetProcessHeap = 5,
    HeapAlloc = 6,
    HeapFree = 7,
    LoadLibraryA = 8,
    GetProcAddress = 9,
    CreateThread = 10,
    CreateEventA = 11,
    SetEvent = 12,
    WaitForMultipleObjects = 13,
    GetSystemInfo = 14,
    CloseHandle = 15,
}

#[derive(Debug, Clone, Copy)]
pub struct PeLayout {
    pub text_rva: u32,
    pub rdata_rva: u32,
    pub idata_rva: u32,
    pub data_rva: u32,
    pub iat_rvas: [u32; IMPORT_COUNT],
}

#[inline]
fn align_up(v: u32, align: u32) -> u32 {
    (v + align - 1) & !(align - 1)
}

fn idata_size() -> u32 {
    let mut off = DLL_NAME_OFF + "KERNEL32.DLL\0".len();
    for name in IMPORT_NAMES {
        if off & 1 != 0 {
            off += 1;
        }
        off += 2 + name.len() + 1;
    }
    off as u32
}

pub fn layout(text_len: usize, rdata_len: usize, data_size: u32) -> Result<PeLayout, String> {
    let text_vsize = u32::try_from(text_len.max(1)).map_err(|_| "text too large")?;
    let rdata_vsize = u32::try_from(rdata_len.max(1)).map_err(|_| "rdata too large")?;
    let idata_vsize = idata_size();
    let _ = data_size.max(16);

    let rdata_rva = TEXT_RVA
        .checked_add(align_up(text_vsize, SECT_ALIGN))
        .ok_or("image RVA overflow")?;
    let idata_rva = rdata_rva
        .checked_add(align_up(rdata_vsize, SECT_ALIGN))
        .ok_or("image RVA overflow")?;
    let data_rva = idata_rva
        .checked_add(align_up(idata_vsize, SECT_ALIGN))
        .ok_or("image RVA overflow")?;

    let mut iat_rvas = [0u32; IMPORT_COUNT];
    for (i, rva) in iat_rvas.iter_mut().enumerate() {
        *rva = idata_rva + IAT_OFF as u32 + (i as u32) * 8;
    }

    Ok(PeLayout {
        text_rva: TEXT_RVA,
        rdata_rva,
        idata_rva,
        data_rva,
        iat_rvas,
    })
}

fn build_idata(idata_rva: u32) -> Vec<u8> {
    let mut buf = vec![0u8; DLL_NAME_OFF];
    buf.extend_from_slice(b"KERNEL32.DLL\0");

    let mut name_rvas = [0u64; IMPORT_COUNT];
    for (i, name) in IMPORT_NAMES.iter().enumerate() {
        if buf.len() & 1 != 0 {
            buf.push(0);
        }
        name_rvas[i] = (idata_rva + buf.len() as u32) as u64;
        buf.extend_from_slice(&0u16.to_le_bytes()); // Hint = 0
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
    }

    // IMAGE_IMPORT_DESCRIPTOR[0] for KERNEL32.DLL (DESCRIPTOR[1] remains zeroed)
    buf[0..4].copy_from_slice(&(idata_rva + ILT_OFF as u32).to_le_bytes());
    buf[12..16].copy_from_slice(&(idata_rva + DLL_NAME_OFF as u32).to_le_bytes());
    buf[16..20].copy_from_slice(&(idata_rva + IAT_OFF as u32).to_le_bytes());

    for (i, &rva) in name_rvas.iter().enumerate() {
        let bytes = rva.to_le_bytes();
        let ilt_pos = ILT_OFF + i * 8;
        let iat_pos = IAT_OFF + i * 8;
        buf[ilt_pos..ilt_pos + 8].copy_from_slice(&bytes);
        buf[iat_pos..iat_pos + 8].copy_from_slice(&bytes);
    }

    buf
}

fn put_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_section_hdr(
    buf: &mut Vec<u8>,
    name: &[u8; 8],
    vsize: u32,
    vaddr: u32,
    raw_size: u32,
    raw_ptr: u32,
    chars: u32,
) {
    buf.extend_from_slice(name);
    put_u32(buf, vsize);
    put_u32(buf, vaddr);
    put_u32(buf, raw_size);
    put_u32(buf, raw_ptr);
    put_u32(buf, 0);
    put_u32(buf, 0);
    put_u16(buf, 0);
    put_u16(buf, 0);
    put_u32(buf, chars);
}

pub fn emit_pe(text: &[u8], rdata: &[u8], data_size: u32) -> Result<Vec<u8>, String> {
    let lay = layout(text.len(), rdata.len(), data_size)?;
    let idata = build_idata(lay.idata_rva);

    let text_vsize = (text.len() as u32).max(1);
    let rdata_vsize = (rdata.len() as u32).max(1);
    let idata_vsize = idata.len() as u32;
    let data_vsize = data_size.max(16);

    let text_rsize = align_up(text_vsize, FILE_ALIGN);
    let rdata_rsize = align_up(rdata_vsize, FILE_ALIGN);
    let idata_rsize = align_up(idata_vsize, FILE_ALIGN);
    let data_rsize = align_up(data_vsize, FILE_ALIGN);

    let text_off = HEADER_SIZE;
    let rdata_off = text_off + text_rsize;
    let idata_off = rdata_off + rdata_rsize;
    let data_off = idata_off + idata_rsize;
    let total_file_size = (data_off + data_rsize) as usize;
    let size_of_image = lay.data_rva + align_up(data_vsize, SECT_ALIGN);

    let mut out = Vec::with_capacity(total_file_size);

    // DOS Header (64 bytes, e_lfanew = 0x40)
    out.extend_from_slice(b"MZ");
    out.resize(0x3C, 0);
    put_u32(&mut out, 0x40);

    // PE Signature + COFF File Header (24 bytes)
    out.extend_from_slice(b"PE\0\0");
    put_u16(&mut out, 0x8664); // Machine: AMD64
    put_u16(&mut out, 4); // NumberOfSections
    put_u32(&mut out, 0);
    put_u32(&mut out, 0);
    put_u32(&mut out, 0);
    put_u16(&mut out, 240); // SizeOfOptionalHeader
    put_u16(&mut out, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // Optional Header PE32+ (240 bytes)
    put_u16(&mut out, 0x020B); // Magic: PE32+
    out.push(14);
    out.push(0);
    put_u32(&mut out, text_rsize);
    put_u32(&mut out, rdata_rsize + idata_rsize + data_rsize);
    put_u32(&mut out, 0);
    put_u32(&mut out, lay.text_rva);
    put_u32(&mut out, lay.text_rva);
    put_u64(&mut out, IMAGE_BASE);
    put_u32(&mut out, SECT_ALIGN);
    put_u32(&mut out, FILE_ALIGN);
    put_u16(&mut out, 6);
    put_u16(&mut out, 0);
    put_u16(&mut out, 0);
    put_u16(&mut out, 0);
    put_u16(&mut out, 6);
    put_u16(&mut out, 0);
    put_u32(&mut out, 0);
    put_u32(&mut out, size_of_image);
    put_u32(&mut out, HEADER_SIZE);
    put_u32(&mut out, 0);
    put_u16(&mut out, 3); // Subsystem: WINDOWS_CUI
    put_u16(&mut out, 0x0100); // DllCharacteristics: NX_COMPAT
    put_u64(&mut out, 0x10_0000);
    put_u64(&mut out, 0x1_0000);
    put_u64(&mut out, 0x10_0000);
    put_u64(&mut out, 0x1000);
    put_u32(&mut out, 0);
    put_u32(&mut out, 16);

    for i in 0..16 {
        match i {
            1 => {
                put_u32(&mut out, lay.idata_rva);
                put_u32(&mut out, DESC_SIZE as u32);
            }
            12 => {
                put_u32(&mut out, lay.idata_rva + IAT_OFF as u32);
                put_u32(&mut out, THUNK_BYTES as u32);
            }
            _ => {
                put_u32(&mut out, 0);
                put_u32(&mut out, 0);
            }
        }
    }

    put_section_hdr(&mut out, b".text\0\0\0", text_vsize, lay.text_rva, text_rsize, text_off, SCN_TEXT);
    put_section_hdr(&mut out, b".rdata\0\0", rdata_vsize, lay.rdata_rva, rdata_rsize, rdata_off, SCN_RDATA);
    put_section_hdr(&mut out, b".idata\0\0", idata_vsize, lay.idata_rva, idata_rsize, idata_off, SCN_RWDATA);
    put_section_hdr(&mut out, b".data\0\0\0", data_vsize, lay.data_rva, data_rsize, data_off, SCN_RWDATA);

    assert!(out.len() <= HEADER_SIZE as usize);
    out.resize(HEADER_SIZE as usize, 0);

    out.extend_from_slice(text);
    out.resize(rdata_off as usize, 0);

    out.extend_from_slice(rdata);
    out.resize(idata_off as usize, 0);

    out.extend_from_slice(&idata);
    out.resize(total_file_size, 0);

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r_u16(b: &[u8], off: usize) -> u16 {
        u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
    }
    fn r_u32(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    }
    fn r_u64(b: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
    }

    #[test]
    fn pe_header_and_idata_valid() {
        let text = [0x31, 0xC9, 0xFF, 0x15, 0, 0, 0, 0];
        let pe = emit_pe(&text, b"hi\0", 24).unwrap();
        assert_eq!(&pe[0..2], b"MZ");
        let lfanew = r_u32(&pe, 0x3C) as usize;
        assert_eq!(&pe[lfanew..lfanew + 4], b"PE\0\0");
        let coff = lfanew + 4;
        assert_eq!(r_u16(&pe, coff), 0x8664);
        assert_eq!(r_u16(&pe, coff + 2), 4);
        let opt = coff + 20;
        assert_eq!(r_u16(&pe, opt), 0x020B);
        assert_eq!(r_u32(&pe, opt + 16), TEXT_RVA);
        assert_eq!(r_u64(&pe, opt + 24), IMAGE_BASE);
        assert_eq!(r_u16(&pe, opt + 68), 3);
        assert_eq!(r_u16(&pe, opt + 70), 0x0100);

        let lay = layout(text.len(), 3, 24).unwrap();
        let sect_off = opt + 240;
        assert_eq!(&pe[sect_off + 80..sect_off + 88], b".idata\0\0");
        assert_eq!(r_u32(&pe, sect_off + 80 + 36) & 0x8000_0000, 0x8000_0000);
        let idata_file = r_u32(&pe, sect_off + 80 + 20) as usize;
        for i in 0..IMPORT_COUNT {
            let entry = r_u64(&pe, idata_file + IAT_OFF + i * 8);
            assert!(entry > lay.idata_rva as u64);
            let hint_off = idata_file + (entry as u32 - lay.idata_rva) as usize;
            assert!(pe[hint_off + 2..].starts_with(IMPORT_NAMES[i].as_bytes()));
        }
    }
}
