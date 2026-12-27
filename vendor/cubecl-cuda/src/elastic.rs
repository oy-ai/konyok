//! konyok patch (HH-PATCH.md, "Elastic buffers"): buffers whose address range is reserved once and
//! whose memory is committed and returned by byte range.
//!
//! The address never changes, so a captured graph that uses the buffer stays valid. A part with
//! no memory reads as zeros and must not be written.

use crate::compute::CudaServer;
use cubecl_common::device_handle::DeviceHandle;
use cubecl_core::{
    client::Client,
    server::{Handle, ServerError},
};
use cubecl_environment::{backtrace::BackTrace, stream::StreamId};
use std::ops::Range;

/// What an elastic buffer holds, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticUsage {
    /// Address space, rounded up to whole granules.
    pub reserved: u64,
    /// Device memory behind it.
    pub committed: u64,
    /// The unit memory is committed and returned in.
    pub granule: u64,
}

fn on_server<R: Send>(
    client: &Client,
    task: impl FnOnce(&mut CudaServer) -> Result<R, ServerError> + Send,
) -> Result<R, ServerError> {
    DeviceHandle::<CudaServer>::new(client.service_id().device)
        .submit_blocking(task)
        .map_err(|error| ServerError::Generic {
            reason: format!("elastic memory: {error:?}"),
            backtrace: BackTrace::capture(),
        })?
}

/// A buffer of `size` bytes with no memory behind it.
pub fn empty(client: &Client, size: u64) -> Result<Handle, ServerError> {
    let stream = StreamId::current();
    let handle = Handle::new(client.service_id(), stream, size);
    let memory = handle.memory.clone();
    on_server(client, move |server| {
        server.elastic_empty(memory, size, stream)
    })?;
    Ok(handle)
}

/// Put zero-filled memory behind every granule the ranges touch; granules that have memory keep
/// it and its content. On [`OutOfMemory`](cubecl_core::server::IoError::OutOfMemory) the granules
/// committed so far stay. Waits for the device.
pub fn commit(client: &Client, ranges: Vec<(Handle, Range<u64>)>) -> Result<(), ServerError> {
    on_server(client, move |server| server.elastic_resize(ranges, true))
}

/// Return the memory of every granule that lies wholly inside a range. Waits for the device.
pub fn decommit(client: &Client, ranges: Vec<(Handle, Range<u64>)>) -> Result<(), ServerError> {
    on_server(client, move |server| server.elastic_resize(ranges, false))
}

/// What the buffer holds, `None` when it is an ordinary one.
pub fn usage(client: &Client, handle: Handle) -> Result<Option<ElasticUsage>, ServerError> {
    on_server(client, move |server| server.elastic_usage(handle))
}
