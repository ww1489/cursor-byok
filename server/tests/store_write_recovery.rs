//! Verifies that failed writes return usable connections to the Store pool.
use std::time::Duration;

use cursor_server::{
    model::ConversationId,
    store::{BlobEdge, BlobId, Store},
    Error,
};
use sqlx::{pool::PoolConnection, Sqlite};

async fn store_with_one_available_connection(
) -> (tempfile::TempDir, Store, Vec<PoolConnection<Sqlite>>) {
    let directory = tempfile::tempdir().unwrap();
    let database_url = format!(
        "sqlite://{}",
        directory.path().join("recovery.db").display()
    );
    let store = Store::connect(&database_url).await.unwrap();
    let mut held = Vec::new();
    for _ in 1..store.pool().options().get_max_connections() {
        held.push(store.pool().acquire().await.unwrap());
    }
    (directory, store, held)
}

fn assert_foreign_key_error(error: &sqlx::Error) {
    assert!(
        error
            .as_database_error()
            .is_some_and(|error| error.is_foreign_key_violation()),
        "expected a foreign-key violation, got {error:?}"
    );
}

async fn assert_store_writes_recover(store: &Store) {
    tokio::time::timeout(Duration::from_secs(10), async {
        let data = b"valid write after failed transaction";
        let blob = store.put_blob(data, &[]).await.unwrap();
        assert_eq!(
            store.get_blob(&blob).await.unwrap().as_deref(),
            Some(data.as_slice())
        );
        let conversation_id = ConversationId::new("after-failed-write");
        let checkpoint = store.ensure_conversation(&conversation_id).await.unwrap();
        assert_eq!(
            store
                .conversation(&conversation_id)
                .await
                .unwrap()
                .unwrap()
                .current_checkpoint_id,
            checkpoint
        );
        let details = store.clear_statistics_storage().await.unwrap();
        assert_eq!((details.call_count, details.trace_count), (0, 0));
        let all = store.clear_all_statistics_storage().await.unwrap();
        assert_eq!((all.call_count, all.trace_count), (0, 0));
    })
    .await
    .expect("subsequent Store writes must not hang after a failed transaction");
}

#[tokio::test]
async fn failed_sqlx_commit_rolls_back_before_store_reuses_connection() {
    let (_directory, store, held) = store_with_one_available_connection().await;
    let mut transaction = store.pool().begin_with("BEGIN IMMEDIATE").await.unwrap();
    sqlx::query("PRAGMA defer_foreign_keys = ON")
        .execute(&mut *transaction)
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO checkpoint_messages(checkpoint_id, ordinal, conversation_id, message_id)
         VALUES (999999, 0, 'missing-conversation', 'missing-message')",
    )
    .execute(&mut *transaction)
    .await
    .expect("the invalid foreign key must be deferred until COMMIT");
    let error = transaction.commit().await.unwrap_err();
    assert_foreign_key_error(&error);
    assert_store_writes_recover(&store).await;
    let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM checkpoint_messages")
        .fetch_one(store.pool())
        .await
        .unwrap();
    assert_eq!(count, 0, "failed COMMIT must roll back its changes");
    drop(held);
    store.pool().close().await;
}

#[tokio::test]
async fn failed_store_blob_commit_rolls_back_and_next_write_succeeds() {
    let (_directory, store, held) = store_with_one_available_connection().await;
    // All other pool slots remain checked out, so the public Store method must
    // use this connection and subsequent writes must exercise its recovery.
    let mut connection = store.pool().acquire().await.unwrap();
    sqlx::query("PRAGMA defer_foreign_keys = ON")
        .execute(&mut *connection)
        .await
        .unwrap();
    drop(connection);

    let data = b"parent whose child does not exist";
    let error = store
        .put_blob(
            data,
            &[BlobEdge {
                child: BlobId::digest(b"missing child"),
                field_name: "child".into(),
            }],
        )
        .await
        .unwrap_err();
    match error {
        Error::Database(error) => assert_foreign_key_error(&error),
        error => panic!("expected a database foreign-key violation, got {error:?}"),
    }
    assert_store_writes_recover(&store).await;
    assert_eq!(store.get_blob(&BlobId::digest(data)).await.unwrap(), None);
    let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM blob_edges")
        .fetch_one(store.pool())
        .await
        .unwrap();
    assert_eq!(
        count, 0,
        "failed Store transaction must leave no partial edges"
    );
    drop(held);
    store.pool().close().await;
}

#[tokio::test]
async fn store_write_recovers_after_sqlite_full_automatically_rolls_back() {
    let (_directory, store, held) = store_with_one_available_connection().await;
    let mut connection = store.pool().acquire().await.unwrap();
    let original_limit: i64 = sqlx::query_scalar("PRAGMA max_page_count")
        .fetch_one(&mut *connection)
        .await
        .unwrap();
    let page_count: i64 = sqlx::query_scalar("PRAGMA page_count")
        .fetch_one(&mut *connection)
        .await
        .unwrap();
    let page_size: i64 = sqlx::query_scalar("PRAGMA page_size")
        .fetch_one(&mut *connection)
        .await
        .unwrap();
    let limit = page_count + 1;
    let applied: i64 = sqlx::query_scalar(&format!("PRAGMA max_page_count = {limit}"))
        .fetch_one(&mut *connection)
        .await
        .unwrap();
    assert_eq!(applied, limit);
    let original_handle = connection
        .lock_handle()
        .await
        .unwrap()
        .as_raw_handle()
        .as_ptr() as usize;
    drop(connection);

    // More than the entire allowed database size, including any free pages.
    let data = vec![0x5a; usize::try_from(page_size * (limit + 1)).unwrap()];
    let error = store.put_blob(&data, &[]).await.unwrap_err();
    match &error {
        Error::Database(error) => assert_eq!(
            error
                .as_database_error()
                .and_then(|error| error.code())
                .as_deref(),
            Some("13"),
            "the fixture must trigger SQLITE_FULL, got {error:?}"
        ),
        error => panic!("expected SQLITE_FULL from Store::put_blob, got {error:?}"),
    }

    let mut connection = store.pool().acquire().await.unwrap();
    let recovered_handle = connection
        .lock_handle()
        .await
        .unwrap()
        .as_raw_handle()
        .as_ptr() as usize;
    let restored: i64 = sqlx::query_scalar(&format!("PRAGMA max_page_count = {original_limit}"))
        .fetch_one(&mut *connection)
        .await
        .unwrap();
    assert_eq!(restored, original_limit);
    eprintln!(
        "Store failure: {error}; same native connection after failure: {}; page limit restored: {restored}",
        original_handle == recovered_handle
    );
    drop(connection);
    assert_eq!(store.get_blob(&BlobId::digest(&data)).await.unwrap(), None);
    assert_store_writes_recover(&store).await;
    drop(held);
    store.pool().close().await;
}

#[tokio::test]
async fn dropped_sqlx_transaction_rolls_back_before_store_reuses_connection() {
    let (_directory, store, held) = store_with_one_available_connection().await;
    let mut transaction = store.pool().begin_with("BEGIN IMMEDIATE").await.unwrap();
    let data = b"uncommitted blob";
    let blob = BlobId::digest(data);
    sqlx::query("INSERT INTO blobs(blob_id, data, created_at_ms) VALUES (?, ?, 1)")
        .bind(blob.as_bytes().as_slice())
        .bind(data.as_slice())
        .execute(&mut *transaction)
        .await
        .unwrap();
    drop(transaction);
    assert_store_writes_recover(&store).await;
    assert_eq!(store.get_blob(&blob).await.unwrap(), None);
    drop(held);
    store.pool().close().await;
}
