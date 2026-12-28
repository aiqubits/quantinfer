//! Logical quantized storage and descriptor primitives.

mod descriptor;
mod k;
mod packed_q4;
mod panels;
mod q6_panels;
pub use panels::{
    AffineKOutputPanels, AffineKPanel, OutputPanel, OutputPanels, Q4KOutputPanels, Q4KPanel,
    Q4OutputPanels, Q4Panel, Q5KOutputPanels, Q5KPanel, Q8OutputPanels, Q8Panel,
};
pub use q6_panels::{Q6KOutputPanels, Q6KPanel};
mod q4;
mod q8;

pub const Q8_0_BLOCK_SIZE: usize = 32;
/// Logical output-row storage layout used by quantized matrix providers.
pub const OUTPUT_ROWS_LAYOUT: &str = "output_rows";
pub const Q4_0_BLOCK_SIZE: usize = 32;
pub const Q4_K_BLOCK_SIZE: usize = 256;

pub use descriptor::{
    QuantizationAxis, QuantizationScheme, QuantizedTensorDescriptor, ScaleType, StorageType,
    TensorStorageDescriptor, ZeroPointType,
};
pub use k::{Q5KBlock, Q6KBlock, QuantizedTensorQ5K, QuantizedTensorQ6K};
pub use packed_q4::{PackedQ4_0Block, PackedQuantizedTensor4};
pub use q4::{Q4KBlock, Q4_0Block, QuantizedTensor4, QuantizedTensorQ4K};
pub use q8::{Q8_0Block, QuantizedTensor};
