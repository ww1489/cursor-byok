//! Assigns stable identities to Cursor messages that omit their wire ID.
use prost::Message as _;

use crate::{cursor::protocol::proto::agent::v1 as pb, store::BlobId};

pub(crate) fn identify_user_message(user: &pb::UserMessage) -> pb::UserMessage {
    let mut user = user.clone();
    if user.message_id.is_empty() {
        user.message_id = format!(
            "synthetic:{}",
            BlobId::digest(&user.encode_to_vec()).to_base64()
        );
    }
    user
}
