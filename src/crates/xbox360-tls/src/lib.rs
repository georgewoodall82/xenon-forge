//! TLS client connections over a [`TcpStream`], so that a program can speak
//! HTTPS. The protocol is `rustls` and the cryptography is pure Rust (RustCrypto),
//! as nothing that needs per-processor assembly runs on a PowerPC. Servers are
//! checked against the Mozilla root certificates in `webpki-roots` and against
//! the console's clock, so the console's date must be right.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use rustls::pki_types::ServerName;
use rustls::{CipherSuite, ClientConfig, ClientConnection, RootCertStore, StreamOwned};

#[cfg(target_os = "xbox360")]
mod random;

/// The settings every connection shares, made once.
fn config() -> Arc<ClientConfig> {
    static CONFIG: OnceLock<Arc<ClientConfig>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let mut provider = rustls_rustcrypto::provider();
            // In software ChaCha20 is several times faster than AES-GCM, and
            // no processor this runs on has AES instructions. Many servers
            // follow the client's order; some take AES-256 whenever it is
            // offered, so for TLS 1.3 it is not. AES-128 stays, which every
            // server has.
            provider.cipher_suites.retain(|suite| suite.suite() != CipherSuite::TLS13_AES_256_GCM_SHA384);
            provider.cipher_suites.sort_by_key(|suite| !format!("{:?}", suite.suite()).contains("CHACHA20"));
            let provider = Arc::new(provider);
            let roots = RootCertStore { roots: webpki_roots::TLS_SERVER_ROOTS.to_vec() };
            let config = ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .expect("the provider supports the default protocol versions")
                .with_root_certificates(roots)
                .with_no_client_auth();
            Arc::new(config)
        })
        .clone()
}

fn failed(error: impl std::error::Error + Send + Sync + 'static) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error)
}

static RECEIVED: AtomicU64 = AtomicU64::new(0);
static WORKING: AtomicU64 = AtomicU64::new(0);
static SUITE: AtomicU32 = AtomicU32::new(0);

/// What reading from all connections has come to since the program started:
/// bytes given to callers, and time spent in [`TlsStream::read`] other than
/// waiting for the network, which is mostly decrypting. It shows whether the
/// processor or the network limits a transfer.
pub fn spent() -> (u64, Duration) {
    (RECEIVED.load(Ordering::Relaxed), Duration::from_micros(WORKING.load(Ordering::Relaxed)))
}

/// The code of the cipher suite the last connection agreed on, such as 0x1303
/// for TLS 1.3 with ChaCha20-Poly1305. Zero before there has been one.
pub fn last_suite() -> u16 {
    SUITE.load(Ordering::Relaxed) as u16
}

/// The connection underneath, counting the time spent waiting on it.
struct Timed {
    tcp: TcpStream,
    waited: Duration,
}

impl Read for Timed {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let began = Instant::now();
        let read = self.tcp.read(buffer);
        self.waited += began.elapsed();
        read
    }
}

impl Write for Timed {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        self.tcp.write(buffer)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.tcp.flush()
    }
}

/// A TLS connection to a server. Reading and writing it is as for the
/// [`TcpStream`] underneath, whose timeouts apply.
pub struct TlsStream {
    inner: StreamOwned<ClientConnection, Timed>,
}

impl TlsStream {
    /// Starts TLS to `host` over `tcp`, which must be connected to it, and
    /// completes the handshake. The server's certificate must be valid for
    /// `host`.
    pub fn connect(host: &str, mut tcp: TcpStream) -> io::Result<TlsStream> {
        let name = ServerName::try_from(host.to_string()).map_err(failed)?;
        let mut connection = ClientConnection::new(config(), name).map_err(failed)?;
        while connection.is_handshaking() {
            connection.complete_io(&mut tcp)?;
        }
        if let Some(suite) = connection.negotiated_cipher_suite() {
            SUITE.store(u16::from(suite.suite()).into(), Ordering::Relaxed);
        }
        Ok(TlsStream { inner: StreamOwned::new(connection, Timed { tcp, waited: Duration::ZERO }) })
    }

    /// The connection underneath, to set timeouts on.
    pub fn tcp(&self) -> &TcpStream {
        &self.inner.sock.tcp
    }
}

impl Read for TlsStream {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let (began, waited) = (Instant::now(), self.inner.sock.waited);
        let read = self.inner.read(buffer);
        let working = began.elapsed().saturating_sub(self.inner.sock.waited - waited);
        WORKING.fetch_add(working.as_micros() as u64, Ordering::Relaxed);
        match read {
            // A server that closes without saying so is how most of them end a
            // reply that has no length.
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(0),
            other => other.inspect(|&bytes| {
                RECEIVED.fetch_add(bytes as u64, Ordering::Relaxed);
            }),
        }
    }
}

impl Write for TlsStream {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        self.inner.write(buffer)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn makes_a_config() {
        assert!(!config().crypto_provider().cipher_suites.is_empty());
    }

    #[test]
    fn offers_chacha20_first() {
        let first = config().crypto_provider().cipher_suites[0].suite();
        assert!(format!("{first:?}").contains("CHACHA20"));
    }

    #[test]
    fn does_not_offer_aes_256_for_tls_13() {
        let offered: Vec<_> = config().crypto_provider().cipher_suites.iter().map(|suite| suite.suite()).collect();
        assert!(!offered.contains(&CipherSuite::TLS13_AES_256_GCM_SHA384));
        assert!(offered.contains(&CipherSuite::TLS13_AES_128_GCM_SHA256));
    }

    #[test]
    fn refuses_a_name_that_is_not_one() {
        let tcp = std::net::TcpListener::bind("127.0.0.1:0").and_then(|l| TcpStream::connect(l.local_addr()?)).unwrap();
        assert!(TlsStream::connect("not a name", tcp).is_err());
    }
}
