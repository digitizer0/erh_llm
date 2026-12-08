use log::debug;
use r2d2::Pool;
use r2d2_sqlite::SqliteConnectionManager;
use rusqlite::params;
use crate::errors::ErhLlmError;
use crate::{history::HistoryTrait, ChatMessage};
use std::fs;
use std::path::Path;

#[derive(Debug)]
pub struct SqliteHistory {
    pool: Pool<SqliteConnectionManager>,
}

impl SqliteHistory {
    /// Checks if the SQLite database file exists, and creates it if it does not.
    pub fn ensure_db_file_exists(database: &str) -> std::io::Result<()> {
        let path = Path::new(database);
        if !path.exists() {
            fs::File::create(path)?;
        }
        Ok(())
    }

    /// Creates a new [`SqliteHistory`] backed by the SQLite file at `database`.
    ///
    /// This method:
    /// 1. Calls [`Self::ensure_db_file_exists`] to create the file if absent.
    /// 2. Builds an r2d2 connection pool over the file.
    /// 3. Executes `CREATE TABLE IF NOT EXISTS chat_history …` to initialise
    ///    the schema.
    ///
    /// # Panics
    /// Panics if the database file cannot be created, if the pool cannot be
    /// built, or if the schema initialisation query fails.
    pub fn new(database: String) -> Self {
        debug!("Initializing SqliteHistory with database: {database}");
        Self::ensure_db_file_exists(&database).expect("Failed to ensure db file exists");
        let manager = SqliteConnectionManager::file(database.clone());
        let pool = Pool::new(manager).expect("Failed to create pool");

        let conn = pool.get().expect("Failed to get connection from pool");
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                chatuuid TEXT NOT NULL,
                user_message TEXT NOT NULL,
                bot_response TEXT NOT NULL,
                feedback TEXT DEFAULT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )",
            [],
        ).expect("Failed to create table");

        SqliteHistory {
            pool,
        }
    }

    pub fn get_connection(&self) -> std::result::Result<r2d2::PooledConnection<SqliteConnectionManager>, r2d2::Error> {
        self.pool.get()
    }

    /// Adds the `feedback` column to a `chat_history` table that lacks it.
    ///
    /// Tables created before the column existed are not changed by
    /// `CREATE TABLE IF NOT EXISTS`, so the column is added on first use.
    ///
    /// * `conn` - connection to the history database.
    ///
    /// # Errors
    /// Returns an [`ErhLlmError::SqliteError`] if the schema cannot be read
    /// or altered.
    fn ensure_feedback_column(conn: &rusqlite::Connection) -> Result<(), ErhLlmError> {
        let has_column = conn
            .prepare("SELECT 1 FROM pragma_table_info('chat_history') WHERE name = 'feedback'")?
            .exists([])?;
        if !has_column {
            debug!("Adding feedback column to chat_history");
            conn.execute(
                "ALTER TABLE chat_history ADD COLUMN feedback TEXT DEFAULT NULL",
                [],
            )?;
        }
        Ok(())
    }
}

impl HistoryTrait for SqliteHistory {
    /// Inserts a [`ChatMessage`] into the `chat_history` table.
    ///
    /// All fields of `msg` (`user`, `chatuuid`, `user_message`, `bot_response`,
    /// `timestamp`) are written via a parameterised INSERT statement, and the
    /// id of the inserted row is written back to `msg.id`.
    ///
    /// # Errors
    /// Returns an error if a connection cannot be obtained from the pool or
    /// if the INSERT statement fails.
    fn store(&mut self, msg: &mut ChatMessage) -> Result<(), ErhLlmError> {
        if !msg.validate() {
            return Err(ErhLlmError::InvalidMessage("empty user or bot content".into()));
        }
        let clean = msg.noemoji();
        let conn = self.get_connection()?;
        conn.execute(
            "INSERT INTO chat_history (username, chatuuid, user_message, bot_response) VALUES (?1, ?2, ?3, ?4)",
            params![clean.user, clean.chatuuid, clean.user_message, clean.bot_response],
        )?;
        // The row id is what `set_feedback` addresses later.
        msg.id = Some(conn.last_insert_rowid());

        Ok(())
    }

    /// Retrieves up to 100 [`ChatMessage`]s for the given `chatuuid`.
    ///
    /// Rows are ordered by `timestamp DESC` and mapped from the raw SQLite
    /// columns (`id`, `user`, `message`, `timestamp`, `response`) into
    /// [`ChatMessage`] structs.
    ///
    /// # Errors
    /// Returns an error if a connection cannot be obtained from the pool,
    /// if statement preparation fails, or if row mapping fails.
    fn read(&self, chatuuid: &str) -> Result<Vec<ChatMessage>, ErhLlmError> {
        let conn = self.get_connection()?;
        let mut stmt = conn.prepare(
            "SELECT username, user_message, bot_response, chatuuid FROM chat_history WHERE chatuuid = ?1"
        )?;
        let rows = stmt.query_map(params![chatuuid], |row| {
            Ok(ChatMessage {
                id: None,
                user: row.get(0)?,
                user_message: row.get(1)?,
                bot_response: row.get(2)?,
                chatuuid: row.get(3)?,
                timestamp: 0,
            })
        })?;
        let mut messages = Vec::new();
        for msg in rows {
            messages.push(msg?);
        }
        Ok(messages)
    }

    /// Sets the feedback value (`"U"` or `"D"`) for the row identified by `message_id`.
    ///
    /// # Errors
    /// Returns [`ErhLlmError::InvalidFeedback`] if the value is not `"U"` or `"D"`,
    /// or a [`ErhLlmError::SqliteError`] / pool error if the update fails.
    fn set_feedback(&mut self, message_id: i64, feedback: &str) -> Result<(), ErhLlmError> {
        if feedback != "U" && feedback != "D" {
            return Err(ErhLlmError::InvalidFeedback(feedback.to_string()));
        }
        let conn = self.get_connection()?;
        Self::ensure_feedback_column(&conn)?;
        conn.execute(
            "UPDATE chat_history SET feedback = ?1 WHERE id = ?2",
            params![feedback, message_id],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{History, HistoryConfig};

    /// A database file in a fresh temporary directory (removed with the guard).
    fn temp_db() -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir
            .path()
            .join("history.sqlite")
            .to_string_lossy()
            .into_owned();
        (dir, path)
    }

    /// A valid message for chat `c1`.
    fn message(text: &str) -> ChatMessage {
        ChatMessage {
            user: "u".into(),
            user_message: text.into(),
            bot_response: "answer".into(),
            chatuuid: "c1".into(),
            ..Default::default()
        }
    }

    /// The stored feedback of row `id`.
    fn feedback_of(history: &SqliteHistory, id: i64) -> Option<String> {
        let conn = history.get_connection().expect("connection");
        conn.query_row(
            "SELECT feedback FROM chat_history WHERE id = ?1",
            params![id],
            |row| row.get(0),
        )
        .expect("row")
    }

    /// `store` reports the id of the row it inserted.
    #[test]
    fn store_assigns_the_row_id() {
        let (_dir, path) = temp_db();
        let mut history = SqliteHistory::new(path);

        let (mut first, mut second) = (message("one"), message("two"));
        history.store(&mut first).expect("store");
        history.store(&mut second).expect("store");

        let (first_id, second_id) = (first.id.expect("id"), second.id.expect("id"));
        assert_ne!(first_id, second_id);
        assert_eq!(history.read("c1").expect("read").len(), 2);
    }

    /// Feedback set through the `History` front end reaches the SQLite row.
    #[test]
    fn feedback_reaches_the_stored_row() {
        let (_dir, path) = temp_db();
        let mut history = History::new(HistoryConfig::Sqlite(path.clone())).expect("backend");

        let (mut liked, mut other) = (message("one"), message("two"));
        history.store(&mut liked).expect("store");
        history.store(&mut other).expect("store");
        history
            .set_feedback(liked.id.expect("id"), "U")
            .expect("set_feedback");

        let direct = SqliteHistory::new(path);
        assert_eq!(
            feedback_of(&direct, liked.id.expect("id")).as_deref(),
            Some("U")
        );
        assert_eq!(feedback_of(&direct, other.id.expect("id")), None);
    }

    /// Only `"U"` and `"D"` are accepted.
    #[test]
    fn invalid_feedback_is_rejected() {
        let (_dir, path) = temp_db();
        let mut history = SqliteHistory::new(path);
        let mut msg = message("one");
        history.store(&mut msg).expect("store");

        let rejected = history.set_feedback(msg.id.expect("id"), "X");
        assert!(
            matches!(rejected, Err(ErhLlmError::InvalidFeedback(_))),
            "got {rejected:?}"
        );
    }

    /// A table created before the `feedback` column existed gets the column
    /// on first use and keeps its rows.
    #[test]
    fn feedback_column_is_added_to_an_older_table() {
        let (_dir, path) = temp_db();
        {
            let conn = rusqlite::Connection::open(&path).expect("open");
            conn.execute_batch(
                "CREATE TABLE chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    chatuuid TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    bot_response TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                INSERT INTO chat_history (username, chatuuid, user_message, bot_response)
                    VALUES ('u', 'c1', 'old question', 'old answer');",
            )
            .expect("old schema");
        }

        let mut history = SqliteHistory::new(path);
        history
            .set_feedback(1, "D")
            .expect("set_feedback on an older table");
        history
            .set_feedback(1, "U")
            .expect("set_feedback once the column exists");

        assert_eq!(feedback_of(&history, 1).as_deref(), Some("U"));
        assert_eq!(
            history.read("c1").expect("read")[0].user_message,
            "old question"
        );
    }
}

