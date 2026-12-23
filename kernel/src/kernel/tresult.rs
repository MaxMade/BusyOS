//! A result that hands the token back in both arms.
//!
//! Every fallible operation behind the lock-level token system consumes a
//! token, and has to give it back whether it succeeds or fails: the caller
//! still holds the locks the token stands for. [`TResult`] is that shape as a
//! type of its own, instead of `Result<(O, Token), (E, Token)>`.
//!
//! # Matching
//!
//! The variants hold the same tuples as before, so a `TResult` is matched
//! like the `Result` it replaces:
//!
//! ```ignore
//! match heap.allocate(layout, token) {
//!     TResult::Ok((ptr, token)) => /* ... */,
//!     TResult::Err((error, token)) => /* ... */,
//! }
//! ```
//!
//! An operation that has nothing to return but the token returns
//! `TResult<Token, (), E>`, matched as `TResult::Ok(((), token))`.
//!
//! # The `?` operator
//!
//! `?` on a `TResult` yields `(O, Token)`, or returns the error together with
//! the token, converted with [`From`]: in a function returning
//! `TResult<Token, _, Errno>`, `?` takes any `TResult<Token, _, E>` with
//! `Errno: From<E>`. The token type has to be the same on both sides, as it
//! is whenever the token is threaded straight through.
//!
//! A plain `impl From<TResult<Token, O, E>> for TResult<Token, O, F>` is not
//! possible: for `E == F` it would overlap with the blanket `impl From<T> for
//! T`. [`err_into`](TResult::err_into) converts explicitly instead.
//!
//! # Dropping
//!
//! A `TResult` is `#[must_use]`: ignoring one loses the token.

use core::convert::Infallible;
use core::fmt::Debug;
use core::mem::ManuallyDrop;
use core::ops::{ControlFlow, FromResidual, Residual, Try};

/// The result of an operation that consumes a token: the token comes back in
/// both arms.
#[must_use = "this `TResult` holds the token, which must not be lost"]
pub enum TResult<Token, O, E> {
    /// Success: the value and the token.
    Ok((O, Token)),
    /// Failure: the error and the token.
    Err((E, Token)),
}

impl<Token, O, E> TResult<Token, O, E> {
    /// Builds a `TResult` from a plain result and the token.
    pub fn from_parts(result: Result<O, E>, token: Token) -> Self {
        match result {
            Ok(value) => TResult::Ok((value, token)),
            Err(error) => TResult::Err((error, token)),
        }
    }

    /// Splits off the token, leaving a plain result.
    pub fn into_parts(self) -> (Result<O, E>, Token) {
        match self {
            TResult::Ok((value, token)) => (Ok(value), token),
            TResult::Err((error, token)) => (Err(error), token),
        }
    }

    /// Whether this is [`TResult::Ok`].
    pub fn is_ok(&self) -> bool {
        matches!(self, TResult::Ok(_))
    }

    /// Whether this is [`TResult::Err`].
    pub fn is_err(&self) -> bool {
        matches!(self, TResult::Err(_))
    }

    /// Maps the value, keeping the token.
    pub fn map<P>(self, f: impl FnOnce(O) -> P) -> TResult<Token, P, E> {
        match self {
            TResult::Ok((value, token)) => TResult::Ok((f(value), token)),
            TResult::Err(error) => TResult::Err(error),
        }
    }

    /// Maps the error, keeping the token.
    pub fn map_err<F>(self, f: impl FnOnce(E) -> F) -> TResult<Token, O, F> {
        match self {
            TResult::Ok(ok) => TResult::Ok(ok),
            TResult::Err((error, token)) => TResult::Err((f(error), token)),
        }
    }

    /// Converts the error with [`From`], as `?` does.
    pub fn err_into<F: From<E>>(self) -> TResult<Token, O, F> {
        self.map_err(F::from)
    }

    /// Continues with `f` on success, handing it the value and the token.
    pub fn and_then<P>(
        self,
        f: impl FnOnce(O, Token) -> TResult<Token, P, E>,
    ) -> TResult<Token, P, E> {
        match self {
            TResult::Ok((value, token)) => f(value, token),
            TResult::Err(error) => TResult::Err(error),
        }
    }

    /// Continues with `f` on failure, handing it the error and the token.
    pub fn or_else<F>(
        self,
        f: impl FnOnce(E, Token) -> TResult<Token, O, F>,
    ) -> TResult<Token, O, F> {
        match self {
            TResult::Ok(ok) => TResult::Ok(ok),
            TResult::Err((error, token)) => f(error, token),
        }
    }

    /// The value and the token.
    ///
    /// # Panics
    ///
    /// On [`TResult::Err`], with the error. Neither the error nor the token is
    /// dropped: either may refuse to be dropped implicitly.
    #[track_caller]
    pub fn unwrap(self) -> (O, Token)
    where
        E: Debug,
    {
        match self {
            TResult::Ok(ok) => ok,
            TResult::Err((error, token)) => {
                core::mem::forget(token);
                let error = ManuallyDrop::new(error);
                panic!(
                    "called `TResult::unwrap()` on an `Err` value: {:?}",
                    &*error
                )
            }
        }
    }

    /// The value and the token.
    ///
    /// # Panics
    ///
    /// On [`TResult::Err`], with `message` and the error, see
    /// [`unwrap`](Self::unwrap).
    #[track_caller]
    pub fn expect(self, message: &str) -> (O, Token)
    where
        E: Debug,
    {
        match self {
            TResult::Ok(ok) => ok,
            TResult::Err((error, token)) => {
                core::mem::forget(token);
                let error = ManuallyDrop::new(error);
                panic!("{message}: {:?}", &*error)
            }
        }
    }

    /// The error and the token.
    ///
    /// # Panics
    ///
    /// On [`TResult::Ok`]. Neither the value nor the token is dropped.
    #[track_caller]
    pub fn unwrap_err(self) -> (E, Token) {
        match self {
            TResult::Ok(ok) => {
                core::mem::forget(ok);
                panic!("called `TResult::unwrap_err()` on an `Ok` value")
            }
            TResult::Err(err) => err,
        }
    }
}

impl<Token, O, E> From<Result<(O, Token), (E, Token)>> for TResult<Token, O, E> {
    fn from(result: Result<(O, Token), (E, Token)>) -> Self {
        match result {
            Ok(ok) => TResult::Ok(ok),
            Err(err) => TResult::Err(err),
        }
    }
}

impl<Token, O, E> From<TResult<Token, O, E>> for Result<(O, Token), (E, Token)> {
    fn from(result: TResult<Token, O, E>) -> Self {
        match result {
            TResult::Ok(ok) => Ok(ok),
            TResult::Err(err) => Err(err),
        }
    }
}

impl<Token, O, E> Try for TResult<Token, O, E> {
    type Output = (O, Token);
    type Residual = TResult<Token, Infallible, E>;

    fn from_output(output: Self::Output) -> Self {
        TResult::Ok(output)
    }

    fn branch(self) -> ControlFlow<Self::Residual, Self::Output> {
        match self {
            TResult::Ok(ok) => ControlFlow::Continue(ok),
            TResult::Err(err) => ControlFlow::Break(TResult::Err(err)),
        }
    }
}

impl<Token, O, E> Residual<(O, Token)> for TResult<Token, Infallible, E> {
    type TryType = TResult<Token, O, E>;
}

impl<Token, O, E, F: From<E>> FromResidual<TResult<Token, Infallible, E>> for TResult<Token, O, F> {
    fn from_residual(residual: TResult<Token, Infallible, E>) -> Self {
        match residual {
            TResult::Ok((never, _)) => match never {},
            TResult::Err((error, token)) => TResult::Err((F::from(error), token)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A token stand-in that refuses to be dropped, as a real one does.
    struct Tok;

    impl Drop for Tok {
        fn drop(&mut self) {
            panic!("token dropped");
        }
    }

    #[derive(Debug, PartialEq)]
    struct Small;

    #[derive(Debug, PartialEq)]
    enum Big {
        Small,
    }

    impl From<Small> for Big {
        fn from(_: Small) -> Self {
            Big::Small
        }
    }

    fn fails(token: Tok) -> TResult<Tok, u32, Small> {
        TResult::Err((Small, token))
    }

    fn succeeds(value: u32, token: Tok) -> TResult<Tok, u32, Small> {
        TResult::Ok((value, token))
    }

    fn chain(fail: bool, token: Tok) -> TResult<Tok, u32, Big> {
        let (a, token) = succeeds(1, token)?;
        let (b, token) = if fail {
            fails(token)?
        } else {
            succeeds(2, token)?
        };
        TResult::Ok((a + b, token))
    }

    #[test]
    fn question_mark_passes_the_value_on() {
        let (value, token) = chain(false, Tok).unwrap();
        assert_eq!(value, 3);
        core::mem::forget(token);
    }

    #[test]
    fn question_mark_converts_the_error_and_returns_the_token() {
        let (error, token) = chain(true, Tok).unwrap_err();
        assert_eq!(error, Big::Small);
        core::mem::forget(token);
    }

    #[test]
    fn combinators_keep_the_token() {
        let (value, token) = succeeds(2, Tok).map(|v| v * 10).unwrap();
        assert_eq!(value, 20);

        let (error, token) = fails(token).err_into::<Big>().unwrap_err();
        assert_eq!(error, Big::Small);

        let (value, token) = fails(token)
            .or_else(|_, token| TResult::<_, _, Small>::Ok((7, token)))
            .and_then(|v, token| succeeds(v + 1, token))
            .unwrap();
        assert_eq!(value, 8);

        let (result, token) = fails(token).into_parts();
        assert_eq!(result, Err(Small));
        let back = TResult::from_parts(result, token);
        assert!(back.is_err());

        let plain: Result<(u32, Tok), (Small, Tok)> = back.into();
        let (_, token) = plain.err().unwrap();
        core::mem::forget(token);
    }
}
