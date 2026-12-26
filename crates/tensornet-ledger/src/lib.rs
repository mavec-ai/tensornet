#![forbid(unsafe_code)]
//! In-memory credit + stake ledger for the local M2 swarm.
//!
//! Units are abstract credits (`layer-token` units). There is no cash-out and
//! no transfer between arbitrary accounts: credits move only through
//! [`Ledger::settle_work`] for verified work, and the starter grant is
//! one-time per node. Persistence, decay, global starter pools and hardware
//! attestation are protocol work scheduled beyond M2; this type is the small,
//! well-tested core those layers will build on.

use std::collections::BTreeMap;

use tensornet_core::NodeId;
use thiserror::Error;

/// Balance of one node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Account {
    pub earned: u64,
    pub starter: u64,
    pub spent: u64,
    pub stake_locked: u64,
    pub slashed: u64,
}

impl Account {
    /// Credits this account may spend right now.
    #[must_use]
    pub fn available(&self) -> u64 {
        self.earned
            .saturating_add(self.starter)
            .saturating_sub(self.spent)
            .saturating_sub(self.stake_locked)
            .saturating_sub(self.slashed)
    }
}

/// Ledger error.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum LedgerError {
    #[error("amount must be greater than zero")]
    ZeroAmount,
    #[error("starter credit was already granted to {0}")]
    StarterAlreadyGranted(NodeId),
    #[error("insufficient credits: need {needed}, available {available}")]
    InsufficientCredits { available: u64, needed: u64 },
    #[error("stake lock of {amount} exceeds available credits {available}")]
    StakeLockExceedsAvailable { available: u64, amount: u64 },
    #[error("stake unlock of {amount} exceeds locked stake {locked}")]
    UnlockExceedsLocked { locked: u64, amount: u64 },
    #[error("slash of {amount} exceeds locked stake {locked}")]
    SlashExceedsStake { locked: u64, amount: u64 },
    #[error("payer and worker must be different nodes")]
    SelfSettlement,
    #[error("balance overflow")]
    Overflow,
}

/// Append-only journal entry. M2 keeps the journal in memory; later
/// milestones persist it (WAL) and replicate it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JournalEntry {
    StarterGrant { node: NodeId, amount: u64 },
    Earn { node: NodeId, amount: u64 },
    Spend { node: NodeId, amount: u64 },
    LockStake { node: NodeId, amount: u64 },
    UnlockStake { node: NodeId, amount: u64 },
    Slash { node: NodeId, amount: u64 },
}

/// In-memory credit + stake ledger.
#[derive(Debug, Default)]
pub struct Ledger {
    accounts: BTreeMap<NodeId, Account>,
    journal: Vec<JournalEntry>,
    slashed_total: u64,
}

impl Ledger {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a copy of `node`'s account (zero account when unknown).
    #[must_use]
    pub fn account(&self, node: NodeId) -> Account {
        self.accounts.get(&node).copied().unwrap_or_default()
    }

    /// Append-only journal of every operation applied so far.
    #[must_use]
    pub fn journal(&self) -> &[JournalEntry] {
        &self.journal
    }

    /// Total credits burned by slashing.
    #[must_use]
    pub const fn slashed_total(&self) -> u64 {
        self.slashed_total
    }

    fn entry(&mut self, node: NodeId) -> &mut Account {
        self.accounts.entry(node).or_default()
    }

    /// Grants one-time starter credit to `node`.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::StarterAlreadyGranted`],
    /// or [`LedgerError::Overflow`].
    pub fn grant_starter(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        if amount == 0 {
            return Err(LedgerError::ZeroAmount);
        }
        if self.account(node).starter != 0 {
            return Err(LedgerError::StarterAlreadyGranted(node));
        }
        self.entry(node).starter = amount;
        self.journal
            .push(JournalEntry::StarterGrant { node, amount });
        Ok(())
    }

    /// Credits verified work to `node`.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`] or [`LedgerError::Overflow`].
    pub fn earn(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        check_amount(amount)?;
        let account = self.entry(node);
        account.earned = account
            .earned
            .checked_add(amount)
            .ok_or(LedgerError::Overflow)?;
        self.journal.push(JournalEntry::Earn { node, amount });
        Ok(())
    }

    /// Spends `amount` from `node`'s available credits.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::InsufficientCredits`],
    /// or [`LedgerError::Overflow`].
    pub fn spend(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        check_amount(amount)?;
        let available = self.account(node).available();
        if available < amount {
            return Err(LedgerError::InsufficientCredits {
                available,
                needed: amount,
            });
        }
        let account = self.entry(node);
        account.spent = account
            .spent
            .checked_add(amount)
            .ok_or(LedgerError::Overflow)?;
        self.journal.push(JournalEntry::Spend { node, amount });
        Ok(())
    }

    /// Atomically pays `worker` for verified work from `payer`.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::SelfSettlement`] when `payer == worker`,
    /// [`LedgerError::ZeroAmount`], [`LedgerError::InsufficientCredits`], or
    /// [`LedgerError::Overflow`]. The operation is atomic: on any error neither
    /// account nor the journal is modified.
    pub fn settle_work(
        &mut self,
        payer: NodeId,
        worker: NodeId,
        amount: u64,
    ) -> Result<(), LedgerError> {
        check_amount(amount)?;
        if payer == worker {
            return Err(LedgerError::SelfSettlement);
        }
        let payer_account = self.account(payer);
        let available = payer_account.available();
        if available < amount {
            return Err(LedgerError::InsufficientCredits {
                available,
                needed: amount,
            });
        }
        // Pre-compute both mutations so an overflow leaves the ledger untouched.
        let new_spent = payer_account
            .spent
            .checked_add(amount)
            .ok_or(LedgerError::Overflow)?;
        let new_earned = self
            .account(worker)
            .earned
            .checked_add(amount)
            .ok_or(LedgerError::Overflow)?;
        self.entry(payer).spent = new_spent;
        self.entry(worker).earned = new_earned;
        self.journal.push(JournalEntry::Spend {
            node: payer,
            amount,
        });
        self.journal.push(JournalEntry::Earn {
            node: worker,
            amount,
        });
        Ok(())
    }

    /// Atomically pays multiple workers for verified work from `payer`.
    ///
    /// Payments are validated in order (zero amount, self-settlement,
    /// duplicate aggregation, total), duplicate workers are aggregated in
    /// first-seen order, and the batch is applied only after all checks
    /// succeed. An empty slice is a no-op. On success one `Spend` entry for
    /// the total is journaled, followed by one `Earn` per unique worker in
    /// first-seen order.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::SelfSettlement`],
    /// [`LedgerError::Overflow`], or [`LedgerError::InsufficientCredits`]
    /// without mutating accounts or the journal.
    pub fn settle_work_batch(
        &mut self,
        payer: NodeId,
        payments: &[(NodeId, u64)],
    ) -> Result<(), LedgerError> {
        if payments.is_empty() {
            return Ok(());
        }
        let mut aggregated: Vec<(NodeId, u64)> = Vec::new();
        let mut total = 0u64;
        for &(worker, amount) in payments {
            check_amount(amount)?;
            if payer == worker {
                return Err(LedgerError::SelfSettlement);
            }
            if let Some((_, sum)) = aggregated.iter_mut().find(|(node, _)| *node == worker) {
                *sum = sum.checked_add(amount).ok_or(LedgerError::Overflow)?;
            } else {
                aggregated.push((worker, amount));
            }
            total = total.checked_add(amount).ok_or(LedgerError::Overflow)?;
        }
        let payer_account = self.account(payer);
        let available = payer_account.available();
        if available < total {
            return Err(LedgerError::InsufficientCredits {
                available,
                needed: total,
            });
        }
        let new_spent = payer_account
            .spent
            .checked_add(total)
            .ok_or(LedgerError::Overflow)?;
        let mut new_earned: Vec<(NodeId, u64)> = Vec::with_capacity(aggregated.len());
        for &(worker, amount) in &aggregated {
            let earned = self
                .account(worker)
                .earned
                .checked_add(amount)
                .ok_or(LedgerError::Overflow)?;
            new_earned.push((worker, earned));
        }
        self.entry(payer).spent = new_spent;
        for (worker, earned) in new_earned {
            self.entry(worker).earned = earned;
        }
        self.journal.push(JournalEntry::Spend {
            node: payer,
            amount: total,
        });
        for (worker, amount) in aggregated {
            self.journal.push(JournalEntry::Earn {
                node: worker,
                amount,
            });
        }
        Ok(())
    }

    /// Locks `amount` of `node`'s available credits as stake.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::StakeLockExceedsAvailable`],
    /// or [`LedgerError::Overflow`].
    pub fn lock_stake(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        check_amount(amount)?;
        let available = self.account(node).available();
        if available < amount {
            return Err(LedgerError::StakeLockExceedsAvailable { available, amount });
        }
        let account = self.entry(node);
        account.stake_locked = account
            .stake_locked
            .checked_add(amount)
            .ok_or(LedgerError::Overflow)?;
        self.journal.push(JournalEntry::LockStake { node, amount });
        Ok(())
    }

    /// Unlocks `amount` of `node`'s locked stake.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`] or [`LedgerError::UnlockExceedsLocked`].
    pub fn unlock_stake(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        check_amount(amount)?;
        let locked = self.account(node).stake_locked;
        if locked < amount {
            return Err(LedgerError::UnlockExceedsLocked { locked, amount });
        }
        self.entry(node).stake_locked = locked - amount;
        self.journal
            .push(JournalEntry::UnlockStake { node, amount });
        Ok(())
    }

    /// Burns `amount` of `node`'s locked stake (slashing).
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::SlashExceedsStake`],
    /// or [`LedgerError::Overflow`].
    pub fn slash(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        check_amount(amount)?;
        let locked = self.account(node).stake_locked;
        if locked < amount {
            return Err(LedgerError::SlashExceedsStake { locked, amount });
        }
        let slashed_total = self
            .slashed_total
            .checked_add(amount)
            .ok_or(LedgerError::Overflow)?;
        let account = self.entry(node);
        account.stake_locked = locked - amount;
        account.slashed = account
            .slashed
            .checked_add(amount)
            .ok_or(LedgerError::Overflow)?;
        self.slashed_total = slashed_total;
        self.journal.push(JournalEntry::Slash { node, amount });
        Ok(())
    }
}

fn check_amount(amount: u64) -> Result<(), LedgerError> {
    if amount == 0 {
        return Err(LedgerError::ZeroAmount);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(byte: u8) -> NodeId {
        NodeId::new([byte; 32])
    }

    #[test]
    fn starter_is_granted_once() {
        let mut ledger = Ledger::new();
        let alice = node(1);
        ledger.grant_starter(alice, 1_000).expect("grant");
        assert_eq!(ledger.account(alice).available(), 1_000);
        assert!(matches!(
            ledger.grant_starter(alice, 1_000),
            Err(LedgerError::StarterAlreadyGranted(id)) if id == alice
        ));
        assert_eq!(ledger.journal().len(), 1);
    }

    #[test]
    fn settle_moves_credits_and_records_journal() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let worker = node(2);
        ledger.grant_starter(payer, 1_000).expect("grant");
        ledger.settle_work(payer, worker, 288).expect("settle");

        assert_eq!(
            ledger.account(payer),
            Account {
                earned: 0,
                starter: 1_000,
                spent: 288,
                stake_locked: 0,
                slashed: 0,
            }
        );
        assert_eq!(ledger.account(payer).available(), 712);
        assert_eq!(ledger.account(worker).earned, 288);
        assert_eq!(ledger.account(worker).available(), 288);
        assert_eq!(
            ledger.journal(),
            &[
                JournalEntry::StarterGrant {
                    node: payer,
                    amount: 1_000
                },
                JournalEntry::Spend {
                    node: payer,
                    amount: 288
                },
                JournalEntry::Earn {
                    node: worker,
                    amount: 288
                },
            ]
        );
    }

    #[test]
    fn overspending_is_rejected_without_mutation() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let worker = node(2);
        ledger.grant_starter(payer, 100).expect("grant");
        let before = ledger.journal().len();
        assert!(matches!(
            ledger.settle_work(payer, worker, 101),
            Err(LedgerError::InsufficientCredits {
                available: 100,
                needed: 101
            })
        ));
        assert_eq!(ledger.journal().len(), before);
        assert_eq!(ledger.account(worker).earned, 0);
    }

    #[test]
    fn self_settlement_and_zero_amounts_are_rejected() {
        let mut ledger = Ledger::new();
        let alice = node(1);
        ledger.grant_starter(alice, 100).expect("grant");
        assert_eq!(
            ledger.settle_work(alice, alice, 10),
            Err(LedgerError::SelfSettlement)
        );
        assert_eq!(ledger.spend(alice, 0), Err(LedgerError::ZeroAmount));
        assert_eq!(ledger.earn(alice, 0), Err(LedgerError::ZeroAmount));
    }

    #[test]
    fn locked_stake_is_not_spendable_and_can_be_slashed() {
        let mut ledger = Ledger::new();
        let alice = node(1);
        ledger.grant_starter(alice, 1_000).expect("grant");
        ledger.lock_stake(alice, 600).expect("lock");
        assert_eq!(ledger.account(alice).available(), 400);
        assert!(matches!(
            ledger.spend(alice, 401),
            Err(LedgerError::InsufficientCredits {
                available: 400,
                needed: 401
            })
        ));
        ledger.slash(alice, 250).expect("slash");
        assert_eq!(ledger.account(alice).stake_locked, 350);
        assert_eq!(ledger.slashed_total(), 250);
        assert_eq!(ledger.account(alice).available(), 400);

        assert_eq!(
            ledger.unlock_stake(alice, 351),
            Err(LedgerError::UnlockExceedsLocked {
                locked: 350,
                amount: 351
            })
        );
        ledger.unlock_stake(alice, 350).expect("unlock");
        assert_eq!(ledger.account(alice).available(), 750);
    }

    #[test]
    fn overflow_is_reported_not_wrapped() {
        let mut ledger = Ledger::new();
        let alice = node(1);
        ledger.earn(alice, u64::MAX).expect("max earn");
        assert_eq!(ledger.earn(alice, 1), Err(LedgerError::Overflow));
    }

    #[test]
    fn failed_settlement_is_atomic() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let worker = node(2);
        ledger.grant_starter(payer, 1_000).expect("grant");
        ledger.earn(worker, u64::MAX).expect("max earn");
        let journal_len = ledger.journal().len();

        // payer can afford it, but crediting the worker would overflow.
        assert_eq!(
            ledger.settle_work(payer, worker, 100),
            Err(LedgerError::Overflow)
        );
        assert_eq!(ledger.account(payer).available(), 1_000);
        assert_eq!(ledger.account(payer).spent, 0);
        assert_eq!(ledger.account(worker).earned, u64::MAX);
        assert_eq!(ledger.journal().len(), journal_len);
    }

    #[test]
    fn settle_work_batch_aggregates_duplicates_and_journals_exact() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let w1 = node(2);
        let w2 = node(3);
        ledger.grant_starter(payer, 1_000).expect("grant");
        ledger
            .settle_work_batch(payer, &[(w1, 100), (w2, 50), (w1, 25)])
            .expect("batch");
        assert_eq!(ledger.account(payer).spent, 175);
        assert_eq!(ledger.account(payer).available(), 825);
        assert_eq!(ledger.account(w1).earned, 125);
        assert_eq!(ledger.account(w2).earned, 50);
        assert_eq!(
            ledger.journal(),
            &[
                JournalEntry::StarterGrant {
                    node: payer,
                    amount: 1_000
                },
                JournalEntry::Spend {
                    node: payer,
                    amount: 175
                },
                JournalEntry::Earn {
                    node: w1,
                    amount: 125
                },
                JournalEntry::Earn {
                    node: w2,
                    amount: 50
                },
            ]
        );
    }

    #[test]
    fn settle_work_batch_empty_is_noop() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        ledger.grant_starter(payer, 100).expect("grant");
        let before = ledger.journal().to_vec();
        let before_payer = ledger.account(payer);
        ledger.settle_work_batch(payer, &[]).expect("empty");
        assert_eq!(ledger.account(payer), before_payer);
        assert_eq!(ledger.account(payer).spent, 0);
        assert_eq!(ledger.journal(), before.as_slice());
    }

    #[test]
    fn settle_work_batch_zero_and_self_rejected_atomically() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let w1 = node(2);
        let w2 = node(3);
        ledger.grant_starter(payer, 100).expect("grant");
        let before_journal = ledger.journal().to_vec();
        let before_payer = ledger.account(payer);
        assert_eq!(
            ledger.settle_work_batch(payer, &[(w1, 10), (w2, 0)]),
            Err(LedgerError::ZeroAmount)
        );
        assert_eq!(
            ledger.settle_work_batch(payer, &[(w1, 10), (payer, 5)]),
            Err(LedgerError::SelfSettlement)
        );
        assert_eq!(ledger.account(payer), before_payer);
        assert_eq!(ledger.account(w1).earned, 0);
        assert_eq!(ledger.account(w2).earned, 0);
        assert_eq!(ledger.journal(), before_journal.as_slice());
    }

    #[test]
    fn settle_work_batch_insufficient_atomic() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let w1 = node(2);
        let w2 = node(3);
        ledger.grant_starter(payer, 100).expect("grant");
        let before = ledger.journal().to_vec();
        assert_eq!(
            ledger.settle_work_batch(payer, &[(w1, 60), (w2, 50), (w1, 1)]),
            Err(LedgerError::InsufficientCredits {
                available: 100,
                needed: 111
            })
        );
        assert_eq!(ledger.account(payer).spent, 0);
        assert_eq!(ledger.account(w1).earned, 0);
        assert_eq!(ledger.account(w2).earned, 0);
        assert_eq!(ledger.journal(), before.as_slice());
    }

    #[test]
    fn settle_work_batch_overflow_aggregate_total_and_earn_atomic() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let w1 = node(2);
        let w2 = node(3);
        ledger.grant_starter(payer, 1_000).expect("grant");
        ledger.earn(w2, u64::MAX).expect("near max");
        let before = ledger.journal().to_vec();
        // Pre-existing earn overflow for w2 leaves w1 and payer untouched.
        assert_eq!(
            ledger.settle_work_batch(payer, &[(w1, 10), (w2, 5)]),
            Err(LedgerError::Overflow)
        );
        assert_eq!(ledger.account(w1).earned, 0);
        assert_eq!(ledger.account(w2).earned, u64::MAX);
        assert_eq!(ledger.account(payer).spent, 0);
        assert_eq!(ledger.journal(), before.as_slice());

        // Duplicate-worker aggregate overflow on a fresh worker: the pair sum
        // itself overflows u64 before any earned balance is considered.
        let mut dup = Ledger::new();
        let payer_d = node(10);
        let worker_d = node(11);
        dup.grant_starter(payer_d, 1_000).expect("grant");
        let dup_before = dup.journal().to_vec();
        assert_eq!(
            dup.settle_work_batch(payer_d, &[(worker_d, u64::MAX), (worker_d, 1)]),
            Err(LedgerError::Overflow)
        );
        assert_eq!(dup.account(worker_d).earned, 0);
        assert_eq!(dup.account(payer_d).spent, 0);
        assert_eq!(dup.journal(), dup_before.as_slice());

        // Zero/self errors take precedence over later insufficient credits.
        let mut precedence = Ledger::new();
        let zero_self = node(99);
        let zero_before_self = precedence.settle_work_batch(zero_self, &[(zero_self, 0)]);
        assert_eq!(zero_before_self, Err(LedgerError::ZeroAmount));
        let zero_before_insufficient =
            precedence.settle_work_batch(node(1), &[(node(2), 1), (node(3), 0)]);
        assert_eq!(zero_before_insufficient, Err(LedgerError::ZeroAmount));
        let self_before_insufficient =
            precedence.settle_work_batch(node(1), &[(node(2), 1), (node(1), 1)]);
        assert_eq!(self_before_insufficient, Err(LedgerError::SelfSettlement));
        assert!(precedence.journal().is_empty());

        // Total overflow across distinct workers is checked before credits.
        let mut total = Ledger::new();
        let payer_t = node(20);
        assert_eq!(
            total.settle_work_batch(payer_t, &[(w1, u64::MAX), (w2, 1)]),
            Err(LedgerError::Overflow)
        );
        assert_eq!(total.account(payer_t).spent, 0);
        assert_eq!(total.account(w1).earned, 0);
        assert_eq!(total.account(w2).earned, 0);
        assert!(total.journal().is_empty());
    }
}
