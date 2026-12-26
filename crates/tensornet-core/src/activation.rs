//! Activation tensors and IEEE 754 binary16 conversion.
//!
//! This module is pure data and validation: activation tensors carry finite
//! values only, and every constructor/deserializer enforces shape, size and
//! finiteness invariants.

use serde::{Deserialize, Deserializer, Serialize};

use crate::CoreError;

/// Maximum activation tensor rows.
pub const MAX_ACTIVATION_ROWS: u32 = 4096;
/// Maximum activation tensor columns.
pub const MAX_ACTIVATION_COLS: u32 = 4096;
/// Maximum activation tensor elements.
pub const MAX_ACTIVATION_ELEMENTS: u32 = 1_048_576;
/// Maximum encoded activation tensor payload bytes (F32).
pub const MAX_ACTIVATION_BYTES: usize = 4 * 1024 * 1024;
/// Largest finite IEEE 754 binary16 value.
pub const F16_MAX_FINITE: f32 = 65504.0;

/// Element encoding for [`ActivationTensor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActivationEncoding {
    /// IEEE 754 binary32, little-endian.
    F32Le,
    /// IEEE 754 binary16, little-endian.
    F16Le,
}

impl ActivationEncoding {
    /// Encoded bytes per element.
    #[must_use]
    pub const fn elem_size(self) -> usize {
        match self {
            Self::F32Le => 4,
            Self::F16Le => 2,
        }
    }
}

/// Validated finite activation tensor in row-major order.
///
/// Fields are private so every value satisfies shape, byte-length and
/// finiteness invariants; deserialization validates them too.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ActivationTensor {
    rows: u32,
    cols: u32,
    encoding: ActivationEncoding,
    data: Vec<u8>,
}

#[derive(Deserialize)]
struct RawActivationTensor {
    rows: u32,
    cols: u32,
    encoding: ActivationEncoding,
    data: Vec<u8>,
}

impl<'de> Deserialize<'de> for ActivationTensor {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawActivationTensor::deserialize(deserializer)?;
        Self::from_bytes(raw.rows, raw.cols, raw.encoding, raw.data)
            .map_err(serde::de::Error::custom)
    }
}

impl ActivationTensor {
    /// Builds a tensor from finite `f32` values, converting to the requested
    /// encoding. Rejects non-finite values and `F16Le` overflow.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidActivation`] for invalid shape/length,
    /// non-finite values, or F16 overflow.
    pub fn from_f32(
        rows: u32,
        cols: u32,
        encoding: ActivationEncoding,
        values: &[f32],
    ) -> Result<Self, CoreError> {
        validate_shape(rows, cols)?;
        let elements = elements(rows, cols);
        if values.len() != elements {
            return Err(CoreError::InvalidActivation(format!(
                "expected {elements} values, got {}",
                values.len()
            )));
        }
        let mut data = Vec::with_capacity(elements * encoding.elem_size());
        match encoding {
            ActivationEncoding::F32Le => {
                for &value in values {
                    if !value.is_finite() {
                        return Err(CoreError::InvalidActivation(
                            "activation value must be finite".to_owned(),
                        ));
                    }
                    data.extend_from_slice(&value.to_le_bytes());
                }
            }
            ActivationEncoding::F16Le => {
                for &value in values {
                    let bits = f32_to_f16_bits(value)?;
                    data.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        Ok(Self {
            rows,
            cols,
            encoding,
            data,
        })
    }

    /// Builds a tensor from raw little-endian bytes, validating shape, byte
    /// length and finiteness of every encoded element.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidActivation`] for invalid shape/length or
    /// non-finite encoded values.
    pub fn from_bytes(
        rows: u32,
        cols: u32,
        encoding: ActivationEncoding,
        data: Vec<u8>,
    ) -> Result<Self, CoreError> {
        validate_shape(rows, cols)?;
        let elements = elements(rows, cols);
        let expected = elements
            .checked_mul(encoding.elem_size())
            .ok_or_else(|| CoreError::InvalidActivation("tensor size overflow".to_owned()))?;
        if data.len() != expected {
            return Err(CoreError::InvalidActivation(format!(
                "expected {expected} bytes, got {}",
                data.len()
            )));
        }
        validate_data(encoding, &data)?;
        Ok(Self {
            rows,
            cols,
            encoding,
            data,
        })
    }

    /// Row count.
    #[must_use]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    /// Column count.
    #[must_use]
    pub const fn cols(&self) -> u32 {
        self.cols
    }

    /// Element encoding.
    #[must_use]
    pub const fn encoding(&self) -> ActivationEncoding {
        self.encoding
    }

    /// Raw encoded payload.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Re-validates shape, length and finiteness invariants.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidActivation`] when an invariant is violated.
    pub fn validate(&self) -> Result<(), CoreError> {
        validate_shape(self.rows, self.cols)?;
        let expected = elements(self.rows, self.cols)
            .checked_mul(self.encoding.elem_size())
            .ok_or_else(|| CoreError::InvalidActivation("tensor size overflow".to_owned()))?;
        if self.data.len() != expected {
            return Err(CoreError::InvalidActivation(format!(
                "expected {expected} bytes, got {}",
                self.data.len()
            )));
        }
        validate_data(self.encoding, &self.data)
    }

    /// Decodes the tensor to row-major `f32` values after validation.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidActivation`] if validation fails.
    pub fn to_f32(&self) -> Result<Vec<f32>, CoreError> {
        self.validate()?;
        let count = elements(self.rows, self.cols);
        let mut values = Vec::with_capacity(count);
        match self.encoding {
            ActivationEncoding::F32Le => {
                for chunk in self.data.chunks_exact(4) {
                    let bytes: [u8; 4] = chunk
                        .try_into()
                        .map_err(|_| CoreError::InvalidActivation("bad f32 chunk".to_owned()))?;
                    values.push(f32::from_le_bytes(bytes));
                }
            }
            ActivationEncoding::F16Le => {
                for chunk in self.data.chunks_exact(2) {
                    let bytes: [u8; 2] = chunk
                        .try_into()
                        .map_err(|_| CoreError::InvalidActivation("bad f16 chunk".to_owned()))?;
                    values.push(f16_bits_to_f32(u16::from_le_bytes(bytes))?);
                }
            }
        }
        Ok(values)
    }
}

fn validate_shape(rows: u32, cols: u32) -> Result<(), CoreError> {
    if rows == 0 || rows > MAX_ACTIVATION_ROWS {
        return Err(CoreError::InvalidActivation(format!(
            "rows must be 1..={MAX_ACTIVATION_ROWS}, got {rows}"
        )));
    }
    if cols == 0 || cols > MAX_ACTIVATION_COLS {
        return Err(CoreError::InvalidActivation(format!(
            "cols must be 1..={MAX_ACTIVATION_COLS}, got {cols}"
        )));
    }
    let count = u64::from(rows) * u64::from(cols);
    if count > u64::from(MAX_ACTIVATION_ELEMENTS) {
        return Err(CoreError::InvalidActivation(format!(
            "tensor elements {count} exceed maximum {MAX_ACTIVATION_ELEMENTS}"
        )));
    }
    Ok(())
}

fn elements(rows: u32, cols: u32) -> usize {
    usize::try_from(u64::from(rows) * u64::from(cols)).unwrap_or(usize::MAX)
}

fn validate_data(encoding: ActivationEncoding, data: &[u8]) -> Result<(), CoreError> {
    match encoding {
        ActivationEncoding::F32Le => {
            for chunk in data.chunks_exact(4) {
                let bytes: [u8; 4] = chunk
                    .try_into()
                    .map_err(|_| CoreError::InvalidActivation("bad f32 chunk".to_owned()))?;
                if !f32::from_le_bytes(bytes).is_finite() {
                    return Err(CoreError::InvalidActivation(
                        "activation value must be finite".to_owned(),
                    ));
                }
            }
        }
        ActivationEncoding::F16Le => {
            for chunk in data.chunks_exact(2) {
                let bytes: [u8; 2] = chunk
                    .try_into()
                    .map_err(|_| CoreError::InvalidActivation("bad f16 chunk".to_owned()))?;
                f16_bits_to_f32(u16::from_le_bytes(bytes))?;
            }
        }
    }
    Ok(())
}

/// Converts a finite `f32` to IEEE 754 binary16 bits with round-to-nearest-even.
///
/// # Errors
///
/// Returns [`CoreError::InvalidActivation`] for non-finite values or finite
/// values whose magnitude exceeds [`F16_MAX_FINITE`].
pub fn f32_to_f16_bits(value: f32) -> Result<u16, CoreError> {
    if !value.is_finite() {
        return Err(CoreError::InvalidActivation(
            "activation value must be finite".to_owned(),
        ));
    }
    if value.abs() > F16_MAX_FINITE {
        return Err(CoreError::InvalidActivation(format!(
            "f16 value {value} exceeds finite maximum {F16_MAX_FINITE}"
        )));
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0 {
        // f32 zero/subnormal is far below half's smallest subnormal.
        return Ok(sign);
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return Err(CoreError::InvalidActivation(format!(
            "f16 value {value} exceeds finite maximum {F16_MAX_FINITE}"
        )));
    }
    if unbiased >= -14 {
        // Normal binary16.
        let mut half_exp = (unbiased + 15) as u32;
        let mut half_frac = frac >> 13;
        let remainder = frac & 0x1fff;
        let half_bit = 0x1000;
        let round_up = remainder > half_bit || (remainder == half_bit && (half_frac & 1) == 1);
        if round_up {
            half_frac += 1;
            if half_frac == 0x400 {
                half_frac = 0;
                half_exp += 1;
            }
        }
        if half_exp >= 31 {
            return Err(CoreError::InvalidActivation(format!(
                "f16 value {value} exceeds finite maximum {F16_MAX_FINITE}"
            )));
        }
        return Ok(sign | ((half_exp as u16) << 10) | half_frac as u16);
    }
    // Subnormal binary16 (or rounds to zero/normal boundary).
    if unbiased < -25 {
        return Ok(sign);
    }
    let shift = (-unbiased - 1) as u32; // 14..=24
    let sig = frac | 0x0080_0000;
    let mant = sig >> shift;
    let remainder = sig & ((1u32 << shift) - 1);
    let half_bit = 1u32 << (shift - 1);
    let round_up = remainder > half_bit || (remainder == half_bit && (mant & 1) == 1);
    let half_frac = mant + u32::from(round_up);
    if half_frac >= 0x400 {
        // Rounded up to the smallest normal.
        return Ok(sign | 0x0400);
    }
    Ok(sign | half_frac as u16)
}

/// Widens IEEE 754 binary16 bits to an exact `f32`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidActivation`] for Inf/NaN half bit patterns.
pub fn f16_bits_to_f32(bits: u16) -> Result<f32, CoreError> {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let exp = u32::from(bits) & 0x7c00;
    let frac = u32::from(bits) & 0x03ff;
    if exp == 0x7c00 {
        return Err(CoreError::InvalidActivation(
            "activation value must be finite".to_owned(),
        ));
    }
    if exp == 0 {
        if frac == 0 {
            return Ok(f32::from_bits(sign));
        }
        let value = (frac as f32) / 16_777_216.0;
        return Ok(if sign != 0 { -value } else { value });
    }
    let f_exp = (exp >> 10) + (127 - 15);
    let f_frac = frac << 13;
    Ok(f32::from_bits(sign | (f_exp << 23) | f_frac))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CoreError;
    use serde::Serialize;

    #[derive(Serialize)]
    struct RawTensor {
        rows: u32,
        cols: u32,
        encoding: ActivationEncoding,
        data: Vec<u8>,
    }

    #[test]
    fn shape_length_and_element_caps_enforced() {
        assert!(ActivationTensor::from_f32(0, 1, ActivationEncoding::F32Le, &[]).is_err());
        assert!(ActivationTensor::from_f32(1, 0, ActivationEncoding::F32Le, &[]).is_err());
        assert!(
            ActivationTensor::from_f32(
                MAX_ACTIVATION_ROWS + 1,
                1,
                ActivationEncoding::F32Le,
                &[0.0]
            )
            .is_err()
        );
        assert!(
            ActivationTensor::from_f32(
                1,
                MAX_ACTIVATION_COLS + 1,
                ActivationEncoding::F32Le,
                &[0.0]
            )
            .is_err()
        );
        let too_many = u64::from(MAX_ACTIVATION_ROWS) * u64::from(MAX_ACTIVATION_COLS);
        assert!(too_many > u64::from(MAX_ACTIVATION_ELEMENTS));
        assert!(
            ActivationTensor::from_bytes(4096, 4096, ActivationEncoding::F16Le, Vec::new())
                .is_err()
        );
        // 4096 * 257 exceeds 1_048_576 elements.
        assert!(
            ActivationTensor::from_bytes(
                4096,
                257,
                ActivationEncoding::F32Le,
                vec![0u8; 4096 * 257 * 4]
            )
            .is_err()
        );
        // Valid lengths for both encodings.
        let f32_tensor =
            ActivationTensor::from_f32(2, 3, ActivationEncoding::F32Le, &[1.0; 6]).expect("f32");
        assert_eq!(f32_tensor.rows(), 2);
        assert_eq!(f32_tensor.cols(), 3);
        assert_eq!(f32_tensor.encoding(), ActivationEncoding::F32Le);
        assert_eq!(f32_tensor.data().len(), 24);
        let f16_tensor =
            ActivationTensor::from_f32(2, 3, ActivationEncoding::F16Le, &[1.0; 6]).expect("f16");
        assert_eq!(
            f16_tensor.data(),
            &[
                0x00, 0x3c, 0x00, 0x3c, 0x00, 0x3c, 0x00, 0x3c, 0x00, 0x3c, 0x00, 0x3c
            ]
        );
        // Wrong byte length rejected for each encoding.
        assert!(ActivationTensor::from_bytes(1, 1, ActivationEncoding::F32Le, vec![0; 3]).is_err());
        assert!(ActivationTensor::from_bytes(1, 1, ActivationEncoding::F16Le, vec![0; 3]).is_err());
        assert!(ActivationTensor::from_f32(1, 1, ActivationEncoding::F32Le, &[1.0, 2.0]).is_err());
    }

    #[test]
    fn f16_pinned_bits_and_midpoints() {
        let cases: [(f32, u16); 11] = [
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (2f32.powi(-14), 0x0400),
            (2f32.powi(-24), 0x0001),
            (-(2f32.powi(-24)), 0x8001),
            (65504.0, 0x7bff),
            (-65504.0, 0xfbff),
            (2f32.powi(-25), 0x0000),
            (3.0 * 2f32.powi(-25), 0x0002),
        ];
        for (value, bits) in cases {
            assert_eq!(
                f32_to_f16_bits(value).expect("finite half"),
                bits,
                "{value}"
            );
            let widened = f16_bits_to_f32(bits).expect("valid half bits");
            if value == 0.0 && value.is_sign_negative() {
                assert!(widened == 0.0 && widened.is_sign_negative());
            } else {
                assert!(widened.is_finite(), "{value}");
            }
        }
        assert_eq!(
            f16_bits_to_f32(0x8000).expect("neg zero").to_bits(),
            0x8000_0000
        );
        assert_eq!(f16_bits_to_f32(0x0000).expect("zero").to_bits(), 0);
        // Midpoint ties to even.
        assert_eq!(
            f32_to_f16_bits(f32::from_bits(0x3f80_1000)).expect("tie 1+2^-11"),
            0x3c00
        );
        assert_eq!(
            f32_to_f16_bits(f32::from_bits(0x3f80_3000)).expect("tie 1+3*2^-11"),
            0x3c02
        );
        // Subnormal tie at 1.5 * 2^-24 rounds to even 2 * 2^-24.
        assert_eq!(
            f32_to_f16_bits(1.5 * 2f32.powi(-24)).expect("sub tie"),
            0x0002
        );
        // Subnormal rounding up to the smallest normal (tie, even upper).
        assert_eq!(
            f32_to_f16_bits(1023.5 * 2f32.powi(-24)).expect("normal carry"),
            0x0400
        );
        assert_eq!(f16_bits_to_f32(0x0400).expect("min normal"), 2f32.powi(-14));
        assert_eq!(ActivationEncoding::F32Le.elem_size(), 4);
        assert_eq!(ActivationEncoding::F16Le.elem_size(), 2);
    }

    #[test]
    fn f16_error_bounds() {
        for value in [1.0f32, 1.2345, 3.5, 100.0, 65504.0] {
            let half = f16_bits_to_f32(f32_to_f16_bits(value).expect("conv")).expect("decode");
            let error = (half - value).abs();
            assert!(error <= value * 2f32.powi(-11), "{value}: error {error}");
        }
        for unit in [1u32, 3, 1023] {
            let value = (unit as f32) * 2f32.powi(-24);
            let half = f16_bits_to_f32(f32_to_f16_bits(value).expect("subnormal")).expect("decode");
            let error = (half - value).abs();
            assert!(error <= 2f32.powi(-25), "{value}: error {error}");
        }
        // Non-exact subnormal: 1.25 * 2^-24 rounds to 1 * 2^-24 (error 2^-26).
        let inexact = 1.25 * 2f32.powi(-24);
        assert_eq!(f32_to_f16_bits(inexact).expect("inexact sub"), 0x0001);
        assert!(f16_bits_to_f32(0x0001).expect("decode").is_finite());
        let decoded = f16_bits_to_f32(f32_to_f16_bits(inexact).expect("conv")).expect("decode");
        assert!((decoded - inexact).abs() <= 2f32.powi(-25));
        assert!(f32_to_f16_bits(65505.0).is_err());
        assert!(f32_to_f16_bits(65504.0 + f32::EPSILON * 65504.0).is_err());
        assert!(f32_to_f16_bits(-65505.0).is_err());
        assert!(f16_bits_to_f32(0x7c00).is_err());
        assert!(f16_bits_to_f32(0xfc00).is_err());
        assert!(f16_bits_to_f32(0x7e00).is_err());
    }

    #[test]
    fn non_finite_rejected_everywhere() {
        assert!(matches!(
            ActivationTensor::from_f32(1, 1, ActivationEncoding::F32Le, &[f32::NAN]),
            Err(CoreError::InvalidActivation(_))
        ));
        assert!(
            ActivationTensor::from_f32(1, 1, ActivationEncoding::F32Le, &[f32::INFINITY]).is_err()
        );
        assert!(
            ActivationTensor::from_f32(1, 1, ActivationEncoding::F32Le, &[f32::NEG_INFINITY])
                .is_err()
        );
        let nan_bytes = f32::NAN.to_le_bytes().to_vec();
        assert!(
            ActivationTensor::from_bytes(1, 1, ActivationEncoding::F32Le, nan_bytes.clone())
                .is_err()
        );
        let inf_bytes = f32::INFINITY.to_le_bytes().to_vec();
        assert!(ActivationTensor::from_bytes(1, 1, ActivationEncoding::F32Le, inf_bytes).is_err());
        assert!(
            ActivationTensor::from_bytes(1, 1, ActivationEncoding::F16Le, vec![0x00, 0x7c])
                .is_err()
        );
        assert!(
            ActivationTensor::from_bytes(1, 1, ActivationEncoding::F16Le, vec![0x00, 0x7e])
                .is_err()
        );
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(ActivationTensor::from_f32(1, 1, ActivationEncoding::F16Le, &[bad]).is_err());
            assert!(f32_to_f16_bits(bad).is_err());
        }
        for bits in [0x7c00u16, 0x7e00, 0xfc00, 0xfe00] {
            assert!(f16_bits_to_f32(bits).is_err());
            let bad = postcard::to_allocvec(&RawTensor {
                rows: 1,
                cols: 1,
                encoding: ActivationEncoding::F16Le,
                data: bits.to_le_bytes().to_vec(),
            })
            .expect("encode raw");
            assert!(postcard::from_bytes::<ActivationTensor>(&bad).is_err());
        }
        // Custom Deserialize validates finiteness and shape/length.
        let bad = postcard::to_allocvec(&RawTensor {
            rows: 1,
            cols: 1,
            encoding: ActivationEncoding::F32Le,
            data: nan_bytes,
        })
        .expect("encode raw");
        assert!(postcard::from_bytes::<ActivationTensor>(&bad).is_err());
        let bad_len = postcard::to_allocvec(&RawTensor {
            rows: 1,
            cols: 1,
            encoding: ActivationEncoding::F32Le,
            data: vec![0; 3],
        })
        .expect("encode raw");
        assert!(postcard::from_bytes::<ActivationTensor>(&bad_len).is_err());
        let good = postcard::to_allocvec(&RawTensor {
            rows: 1,
            cols: 2,
            encoding: ActivationEncoding::F32Le,
            data: [1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat(),
        })
        .expect("encode raw");
        let decoded: ActivationTensor = postcard::from_bytes(&good).expect("valid raw");
        assert_eq!(decoded.to_f32().expect("decode"), vec![1.0, 2.0]);
    }

    #[test]
    fn to_f32_round_trip_and_max_tensor() {
        let values = [0.0, -0.0, 1.5, -2.25, 3.0e-5, 65504.0];
        let tensor =
            ActivationTensor::from_f32(1, values.len() as u32, ActivationEncoding::F32Le, &values)
                .expect("f32 tensor");
        assert_eq!(tensor.to_f32().expect("decode"), values);
        // -0.0 keeps exact F32Le sign-bit bytes and decodes back as negative zero.
        assert_eq!(&tensor.data()[4..8], &(-0.0f32).to_le_bytes());
        assert_eq!(tensor.to_f32().expect("decode")[1].to_bits(), 0x8000_0000);
        let via_deser: ActivationTensor =
            postcard::from_bytes(&postcard::to_allocvec(&tensor).expect("encode")).expect("decode");
        assert_eq!(via_deser, tensor);
        assert_eq!(
            via_deser.to_f32().expect("decode")[1].to_bits(),
            0x8000_0000
        );
        // Full element cap: 4096 * 256 = 1_048_576 elements, 4 MiB F32 data.
        let max = ActivationTensor::from_bytes(
            MAX_ACTIVATION_ROWS,
            256,
            ActivationEncoding::F32Le,
            vec![0u8; MAX_ACTIVATION_BYTES],
        )
        .expect("max tensor fits");
        assert_eq!(max.data().len(), MAX_ACTIVATION_BYTES);
        assert_eq!(
            max.to_f32().expect("decode").len(),
            MAX_ACTIVATION_ELEMENTS as usize
        );
        // F16 encoding accepts 1.0 and returns exactly 1.0 after widening.
        let half =
            ActivationTensor::from_f32(1, 1, ActivationEncoding::F16Le, &[1.0]).expect("half");
        assert_eq!(half.to_f32().expect("decode"), vec![1.0]);
    }
}
