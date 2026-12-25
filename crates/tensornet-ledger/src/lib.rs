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
}
