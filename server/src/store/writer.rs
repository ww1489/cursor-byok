//! Serializes write transactions and discards connections after failed writes.
use std::sync::Arc;

use sqlx::{pool::PoolConnection, Connection, Sqlite, Transaction};
use tokio::sync::{Mutex, MutexGuard};

use crate::Result;

use super::Store;

#[derive(Clone, Default)]
pub(crate) struct WriteCoordinator {
    lock: Arc<Mutex<()>>,
}

impl WriteCoordinator {
    pub(crate) async fn lock(&self) -> MutexGuard<'_, ()> {
        self.lock.lock().await
    }
}

pub(crate) struct WriteSession<'a> {
    connection: Option<PoolConnection<Sqlite>>,
    _write: MutexGuard<'a, ()>,
}

impl Store {
    pub(crate) async fn write_session(&self) -> Result<WriteSession<'_>> {
        let write = self.writes.lock().await;
        let connection = self.pool.acquire().await?;
        Ok(WriteSession {
            connection: Some(connection),
            _write: write,
        })
    }
}

impl WriteSession<'_> {
    pub(crate) async fn begin(&mut self) -> Result<Transaction<'_, Sqlite>> {
        Ok(self
            .connection
            .as_mut()
            .expect("write session already committed")
            .begin()
            .await?)
    }

    pub(crate) async fn begin_immediate(&mut self) -> Result<Transaction<'_, Sqlite>> {
        Ok(self
            .connection
            .as_mut()
            .expect("write session already committed")
            .begin_with("BEGIN IMMEDIATE")
            .await?)
    }

    pub(crate) fn committed(&mut self) {
        // Release the connection for readback while retaining the write lock.
        drop(self.connection.take());
    }
}

impl Drop for WriteSession<'_> {
    fn drop(&mut self) {
        if let Some(connection) = &mut self.connection {
            // SQLITE_FULL can roll back inside SQLite without clearing SQLx's
            // transaction depth. Such a connection cannot safely return to the pool.
            connection.close_on_drop();
        }
    }
}
