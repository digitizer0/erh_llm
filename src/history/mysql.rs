use mysql::*;
use mysql::prelude::*;
use log::debug;

use crate::errors::ErhLlmError;
use crate::ChatMessage;
use crate::history::HistoryTrait;

/// Remove `<think>…</think>` blocks from a stored response.
fn strip_think(s: String) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    loop {
        match rest.find("<think>") {
            None => { out.push_str(rest); break; }
            Some(start) => {
                out.push_str(&rest[..start]);
                rest = &rest[start + "<think>".len()..];
                match rest.find("</think>") {
                    None => break,
                    Some(end) => rest = &rest[end + "</think>".len()..],
                }
            }
        }
    }
    out.trim().to_string()
}

/// Maximum number of turns [`MysqlHistory::read`] returns (caps token usage).
pub const HISTORY_LIMIT: usize = 40;

/// Newest turns of one chat first; `id` breaks timestamp ties. Parameters:
/// `chatuuid`, row limit ([`HISTORY_LIMIT`]).
const RECENT_HISTORY_SQL: &str = "SELECT username, user_message, bot_response, chatuuid \
     FROM chat_history WHERE chatuuid = ? \
     ORDER BY timestamp DESC, id DESC LIMIT ?";

/// Turns rows fetched newest-first into chronological (oldest-first) order.
///
/// * `newest_first` - rows as returned by [`RECENT_HISTORY_SQL`].
fn chronological<T>(mut newest_first: Vec<T>) -> Vec<T> {
    newest_first.reverse();
    newest_first
}

#[derive(Debug)]
pub struct MysqlHistory {
    pool: Pool,
}

impl MysqlHistory {
    /// Creates a new [`MysqlHistory`] by parsing `config` as a MySQL connection
    /// URL (e.g. `mysql://user:pass@host:3306/db`) and establishing a
    /// connection pool.
    ///
    /// # Panics
    /// Panics if the URL is invalid or if the pool cannot be created.
    pub fn new(config: String) -> Self {
        let opts = Opts::from_url(&config).unwrap();
        let pool = Pool::new(opts).unwrap();
        MysqlHistory { pool }
    }

    /// Acquires a pooled connection and ensures the `chat_history` table exists.
    ///
    /// The `CREATE TABLE IF NOT EXISTS` statement is executed on every call so
    /// that the schema is always present without requiring a separate migration
    /// step.
    ///
    /// # Errors
    /// Returns a [`mysql::Error`] if a connection cannot be obtained from the
    /// pool or if the DDL statement fails.
    pub fn get_connection(&self) -> Result<PooledConn, mysql::Error> {
        let mut conn = self.pool.get_conn()?;

        conn.query_drop(
            r#"CREATE TABLE IF NOT EXISTS chat_history (
                id BIGINT PRIMARY KEY AUTO_INCREMENT,
                username VARCHAR(60),
                chatuuid VARCHAR(64) NOT NULL,
                user_message TEXT NOT NULL,
                bot_response TEXT NOT NULL,
                feedback CHAR(1) DEFAULT NULL,
                timestamp DATETIME(6) DEFAULT CURRENT_TIMESTAMP(6)
            )"#
        )?;
        debug!("Database initialized successfully.");
        Ok(conn)
    }

}

impl HistoryTrait for MysqlHistory {
    /// Validates and inserts a [`ChatMessage`] into the `chat_history` table.
    ///
    /// The message is validated via [`ChatMessage::validate`] and sanitised
    /// with [`ChatMessage::noemoji`] before insertion.  The INSERT uses a
    /// parameterised query to prevent SQL injection.  The id of the inserted
    /// row is written back to `msg.id`.
    ///
    /// # Errors
    /// Returns an error if validation fails, if a connection cannot be
    /// obtained, or if the INSERT statement fails.
    fn store(&mut self, msg: &mut ChatMessage) -> Result<(), ErhLlmError> {
        if !msg.validate() {
            return Err(ErhLlmError::InvalidMessage("empty user or bot content".into()));
        }
        let clean = msg.noemoji();
        let mut conn = self.get_connection()?;
        let params = (
            clean.user,
            clean.chatuuid,
            clean.user_message,
            clean.bot_response,
        );
        let inserted_id = conn
            .exec_iter(
                "INSERT INTO chat_history (username, chatuuid, user_message, bot_response) VALUES (?, ?, ?, ?)",
                params,
            )?
            .last_insert_id();
        // The row id is what `set_feedback` addresses later. An id beyond
        // `i64` cannot be represented in `ChatMessage` and is left unset.
        msg.id = inserted_id.and_then(|id| i64::try_from(id).ok());
        Ok(())
    }

    /// Retrieves the newest [`HISTORY_LIMIT`] [`ChatMessage`]s for `chatuuid`,
    /// oldest first.
    ///
    /// The SELECT fetches the newest rows (`ORDER BY timestamp DESC, id DESC
    /// LIMIT`), which are then reversed into chronological order and mapped
    /// via [`ChatMessage::from_tuple`] with think blocks stripped.
    ///
    /// # Errors
    /// Returns an error if a connection cannot be obtained or if the SELECT
    /// query fails.
    fn read(&self, chatuuid: &str) -> Result<Vec<crate::ChatMessage>, ErhLlmError> {
        let mut conn = self.get_connection()?;
        let newest_first: Vec<(String, String, String, String)> = conn.exec(RECENT_HISTORY_SQL, (chatuuid, HISTORY_LIMIT as u64))?;
        let result: Vec<ChatMessage> = chronological(newest_first)
            .into_iter()
            .map(|mut row| {
                // Strip think-block content that may have been stored before
                // the streaming filter was in place.
                row.2 = strip_think(row.2);
                ChatMessage::from_tuple(row)
            })
            .collect();
        Ok(result)
    }

    /// Sets the feedback value (`"U"` or `"D"`) for the row identified by `message_id`.
    ///
    /// # Errors
    /// Returns [`ErhLlmError::InvalidFeedback`] if the value is not `"U"` or `"D"`,
    /// or a [`ErhLlmError::MysqlError`] if the update fails.
    fn set_feedback(&mut self, message_id: i64, feedback: &str) -> Result<(), ErhLlmError> {
        if feedback != "U" && feedback != "D" {
            return Err(ErhLlmError::InvalidFeedback(feedback.to_string()));
        }
        let mut conn = self.get_connection()?;
        conn.exec_drop(
            "UPDATE chat_history SET feedback = ? WHERE id = ?",
            (feedback, message_id),
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The query selects the newest rows, limited by a bound parameter.
    #[test]
    fn query_takes_newest_rows() {
        assert!(RECENT_HISTORY_SQL.contains("ORDER BY timestamp DESC, id DESC"));
        assert!(RECENT_HISTORY_SQL.ends_with("LIMIT ?"));
    }

    /// Newest-first rows come back oldest-first.
    #[test]
    fn rows_are_returned_chronologically() {
        assert_eq!(chronological(vec![3, 2, 1]), vec![1, 2, 3]);
        assert!(chronological(Vec::<i32>::new()).is_empty());
    }
}
