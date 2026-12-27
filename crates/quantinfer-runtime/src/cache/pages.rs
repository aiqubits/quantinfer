//! F32 token pages shared by cloned cache branches. Partial tail pages are
//! copied on the first write. Logical history never crosses request boundaries.
use crate::{Result, RuntimeError};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub(crate) struct Pages {
    pages: Vec<Arc<Vec<f32>>>,
    size: usize,
    len: usize,
}

impl Pages {
    pub fn new(size: usize) -> Self {
        Self {
            pages: Vec::new(),
            size,
            len: 0,
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn blocks(&self) -> &[Arc<Vec<f32>>] {
        &self.pages
    }
    pub fn allocated(&self) -> usize {
        self.pages.iter().map(|p| p.capacity()).sum()
    }
    pub fn reserve(&mut self, n: usize, maximum: usize) -> Result<()> {
        let fail = || RuntimeError::InvalidInput("cannot reserve KV pages".into());
        if n > maximum {
            return Err(fail());
        }
        let needed = n.div_ceil(self.size);
        self.pages
            .try_reserve(needed.saturating_sub(self.pages.len()))
            .map_err(|_| fail())?;
        let allocate = |capacity, prefix: &[f32]| -> Result<_> {
            let mut page = Vec::new();
            page.try_reserve_exact(capacity).map_err(|_| fail())?;
            page.extend_from_slice(prefix);
            page.resize(capacity, 0.);
            Ok(Arc::new(page))
        };
        // Detach shared write targets while allocation can still fail before
        // either K or V is appended. Copy only the visible part of the tail.
        if n > self.len {
            for i in self.len / self.size..needed.min(self.pages.len()) {
                let page = &mut self.pages[i];
                if Arc::strong_count(page) > 1 {
                    let visible = self.len.saturating_sub(i * self.size);
                    *page = allocate(page.len(), &page[..visible])?;
                }
            }
        }
        while self.pages.len() < needed {
            let capacity = (maximum - self.pages.len() * self.size).min(self.size);
            self.pages.push(allocate(capacity, &[])?);
        }
        Ok(())
    }
    pub fn extend(&mut self, mut x: &[f32]) {
        while !x.is_empty() {
            let page = Arc::make_mut(&mut self.pages[self.len / self.size]);
            let pos = self.len % self.size;
            let take = x.len().min(page.len() - pos);
            page[pos..pos + take].copy_from_slice(&x[..take]);
            self.len += take;
            x = &x[take..];
        }
    }
    pub fn truncate(&mut self, len: usize) {
        let old = self.len;
        self.len = self.len.min(len);
        self.pages.truncate(self.len.div_ceil(self.size));
        if self.len < old && !self.len.is_multiple_of(self.size) {
            // A failed batched forward may leave a suffix in the final page.
            // Never expose those values to the next paged attention call.
            let page = Arc::make_mut(self.pages.last_mut().unwrap());
            page[self.len % self.size..].fill(0.);
        }
    }
    pub fn decoded(&self) -> Vec<f32> {
        self.pages
            .iter()
            .flat_map(|p| p.iter().copied())
            .take(self.len)
            .collect()
    }
    /// Pages are token aligned, so an individual head is contiguous.
    pub fn head(&self, start: usize, width: usize) -> &[f32] {
        let pos = start % self.size;
        &self.pages[start / self.size][pos..pos + width]
    }
}
