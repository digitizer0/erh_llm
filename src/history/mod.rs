#[allow(unused)]
use std::sync::Arc;

use log::debug;

use crate::ChatMessage;
use crate::errors::ErhLlmError;

#[cfg(feature="mysql_hist")]
mod mysql;
#[cfg(feature="mysql_hist")]
use crate::history::mysql::MysqlHistory;
#[cfg(feature="sqlite_hist")]
mod sqlite;
#[cfg(feature="sqlite_hist")]
use crate::history::sqlite::SqliteHistory;
#[cfg(feature="mssql_hist")]
mod mssql;
#[cfg(feature="mssql_hist")]
use crate::history::mssql::MsSqlHistory;

pub(crate) trait HistoryTrait {
    /// Persists a [`ChatMessage`] to the backing history store.
    ///
    /// Implementations are expected to assign any backend-generated fields
    /// (e.g. a primary-key `id`) back onto `msg` before returning.
    ///
    /// # Errors
    /// Returns an error if the underlying database operation fails or if
    /// `msg` fails validation.
    fn store(&mut self, msg: &mut ChatMessage) -> Result<(), ErhLlmError>;

    /// Retrieves all [`ChatMessage`]s associated with the given `chatuuid`.
    ///
    /// Messages are returned in the order defined by the backend
    /// (typically ascending by timestamp).
    ///
    /// # Errors
    /// Returns an error if the underlying database query fails.
    fn read(&self, chatuuid: &str) -> Result<Vec<ChatMessage>, ErhLlmError>;

    /// Sets the feedback value for a specific message row identified by
    /// `message_id`.  `feedback` must be `"U"` (thumbs-up) or `"D"` (thumbs-down).
    ///
    /// # Errors
    /// Returns an error if the underlying database update fails.
    fn set_feedback(&mut self, message_id: i64, feedback: &str) -> Result<(), ErhLlmError>;
}

#[derive(Debug, Default,Clone, PartialEq, Eq)]
#[allow(unused)]
pub enum HistoryConfig {
    Sqlite(String),
    Mysql(String),
    MsSql(String),
    None,
    #[default]
    Unknown,
}

#[derive(Debug, Default)]
#[allow(unused)]
pub(crate)  struct History {
#[cfg_attr(not(any(feature="sqlite_hist",feature="mysql_hist")),allow(dead_code))]
    database: String,
#[cfg(feature="sqlite_hist")]
    sqlite: Option<SqliteHistory>,
#[cfg(feature="mysql_hist")]
    mysql: Option<MysqlHistory>,
#[cfg(feature="mssql_hist")]
    mssql: Option<MsSqlHistory>,
}

impl History {
    /// Creates a new [`History`] instance configured by `cfg`.
    ///
    /// The appropriate backend (SQLite, MySQL, or MSSQL) is initialised
    /// based on the variant of [`HistoryConfig`] supplied.  All other
    /// backend fields are set to `None`.
    ///
    /// # Returns
    /// `None` if `cfg` is [`HistoryConfig::None`] or
    /// [`HistoryConfig::Unknown`]: those variants name no backend, so there
    /// is no history to open.
    pub(crate) fn new(cfg: HistoryConfig) -> Option<Self> {
        let history = match cfg {
            HistoryConfig::Sqlite(db) => {
                History {
                    database: db.clone(),
#[cfg(feature="sqlite_hist")]
                    sqlite: Some(SqliteHistory::new(db)),
#[cfg(feature="mysql_hist")]
                    mysql: None,
#[cfg(feature="mssql_hist")]
                    mssql: None,
                }
            }
            HistoryConfig::Mysql(config) => {
                History {
                    database: config.clone(),
#[cfg(feature="sqlite_hist")]
                    sqlite: None,
#[cfg(feature="mysql_hist")]
                    mysql: Some(MysqlHistory::new(config)),
#[cfg(feature="mssql_hist")]
                    mssql: None,
                }
            }
            HistoryConfig::MsSql(config) => {
                History {
                    database: config.clone(),
#[cfg(feature="sqlite_hist")]
                    sqlite: None,
#[cfg(feature="mysql_hist")]
                    mysql: None,
#[cfg(feature="mssql_hist")]
                    mssql: Some(MsSqlHistory::new(config)),
                }
            }
            HistoryConfig::None | HistoryConfig::Unknown => return None,
        };
        Some(history)
    }
}

impl HistoryTrait for History {
    /// Delegates to the active backend's [`HistoryTrait::store`] implementation.
    ///
    /// Iterates through each conditionally-compiled backend in priority order
    /// (SQLite → MySQL → MSSQL) and forwards the call to the first one that
    /// is present.
    ///
    /// # Errors
    /// Returns `"No history backend configured"` if no backend is enabled at
    /// compile time, or propagates the backend-specific error otherwise.
    fn store(&mut self, msg: &mut ChatMessage) -> Result<(), ErhLlmError> {
        debug!("Storing message in history: {msg:?}");

#[cfg(feature="sqlite_hist")]
        if let Some(x) = &mut self.sqlite {
            debug!("Using sqlite history");
            return x.store(msg);
        }

#[cfg(feature="mysql_hist")]
        if let Some(x) = &mut self.mysql {
            debug!("Using mysql history");
            return x.store(msg);
        }

#[cfg(feature="mssql_hist")]
        if let Some(x) = &mut self.mssql {
            debug!("Using mssql history");
            return x.store(msg);
        }

        Err(ErhLlmError::NoHistoryBackend)
    }

    /// Delegates to the active backend's [`HistoryTrait::read`] implementation.
    ///
    /// Iterates through each conditionally-compiled backend in priority order
    /// (SQLite → MySQL → MSSQL) and forwards the call to the first one that
    /// is present.  Returns an empty vector when no backend is compiled in.
    ///
    /// # Errors
    /// Propagates any error returned by the active backend.
    fn read(&self, _chatuuid: &str) -> Result<Vec<ChatMessage>, ErhLlmError> {
#[cfg(feature="sqlite_hist")]
        if let Some(x) = &self.sqlite {
            debug!("Reading sqlite history");
            return Ok(x.read(_chatuuid)?);
        }

#[cfg(feature="mysql_hist")]
        if let Some(x) = &self.mysql {
            debug!("Reading mysql history");
            return Ok(x.read(_chatuuid)?);
        }

#[cfg(feature="mssql_hist")]
        if let Some(x) = &self.mssql {
            debug!("Reading mssql history");
            return Ok(x.read(_chatuuid)?);
        }

        debug!("No history backend configured, returning empty vector.");
        Ok(vec![])
    }

    /// Delegates to the active backend's [`HistoryTrait::set_feedback`]
    /// implementation, in the same priority order as [`HistoryTrait::store`]
    /// (SQLite → MySQL → MSSQL).
    ///
    /// # Errors
    /// Returns [`ErhLlmError::NoHistoryBackend`] if no backend is active, or
    /// propagates the backend-specific error otherwise.
    fn set_feedback(&mut self, message_id: i64, feedback: &str) -> Result<(), ErhLlmError> {
#[cfg(feature="sqlite_hist")]
        if let Some(x) = &mut self.sqlite {
            debug!("Setting feedback via sqlite history");
            return x.set_feedback(message_id, feedback);
        }

#[cfg(feature="mysql_hist")]
        if let Some(x) = &mut self.mysql {
            debug!("Setting feedback via mysql history");
            return x.set_feedback(message_id, feedback);
        }

#[cfg(feature="mssql_hist")]
        if let Some(x) = &mut self.mssql {
            debug!("Setting feedback via mssql history");
            return x.set_feedback(message_id, feedback);
        }
        let _ = (message_id, feedback);
        Err(ErhLlmError::NoHistoryBackend)
    }
    
}

