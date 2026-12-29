// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Token-by-token decoding of the text-to-semantic model, for callers that
//! start synthesizing audio before the sentence is finished.

use super::sampling::{sample, Rng, SamplingParams};
use super::{T2SModel, T2SState, MAX_TOKENS, MIN_TOKENS};
use crate::error::Result;
use crate::tensor::Tensor;

/// A sentence being decoded. Each call to [`T2SStream::next_token`] samples
/// one semantic token until the model ends the sentence.
pub struct T2SStream<'m> {
    state: T2SState<'m>,
    /// Logits for the token about to be sampled.
    logits: Vec<f32>,
    /// Prompt tokens followed by the generated ones; the repetition penalty
    /// looks at all of them.
    history: Vec<i64>,
    prompt_len: usize,
    params: SamplingParams,
    limit: usize,
    eos: usize,
    done: bool,
}

impl<'m> T2SStream<'m> {
    /// Run the prompt and get ready to sample. The arguments are those of
    /// [`T2SModel::generate`].
    pub fn new(
        model: &'m T2SModel,
        phones: &[i64],
        bert: &Tensor,
        prompt: &[i64],
        params: &SamplingParams,
        max_tokens: usize,
    ) -> Result<Self> {
        let (state, logits) = model.start(phones, bert, prompt)?;
        Ok(Self {
            state,
            logits,
            history: prompt.to_vec(),
            prompt_len: prompt.len(),
            params: *params,
            limit: max_tokens.min(MAX_TOKENS),
            eos: model.eos() as usize,
            done: false,
        })
    }

    /// The tokens generated so far.
    pub fn tokens(&self) -> &[i64] {
        &self.history[self.prompt_len..]
    }

    /// Whether the sentence has ended.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Sample the next token. `None` once the model emitted its end token or
    /// the token limit is reached.
    pub fn next_token(&mut self, rng: &mut Rng) -> Option<i64> {
        let index = self.tokens().len();
        if self.done || index >= self.limit {
            if !self.done {
                tracing::warn!(
                    "text-to-semantic model reached {} tokens without an end token",
                    self.limit
                );
            }
            self.done = true;
            return None;
        }
        if index < MIN_TOKENS {
            // Too early to stop: the end token is not a candidate.
            self.logits.truncate(self.eos);
        }
        let (token, most_likely) = sample(&mut self.logits, &self.history, &self.params, rng);
        if token == self.eos || most_likely == self.eos {
            self.done = true;
            return None;
        }
        self.history.push(token as i64);
        if index + 1 < self.limit {
            self.logits = self.state.step(token as i64);
        }
        Some(token as i64)
    }
}
