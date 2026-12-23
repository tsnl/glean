use std::collections::HashMap;

use crate::{Op, Plan};

/// The buffers used so far, each with whether its last use wrote it.
#[derive(Default)]
struct Uses(HashMap<usize, bool>);

impl Uses {
    /// Add those of `op`, and say whether it conflicts with one before it: wgpu puts a barrier
    /// before an op that does.
    fn add(&mut self, op: &Op) -> bool {
        op.uses()
            .into_iter()
            .fold(false, |conflicts, (buffer, writes)| {
                let last = self.0.insert(buffer, writes);
                conflicts || last.is_some_and(|wrote| wrote || writes)
            })
    }
}

/// `ops`, in order, cut into groups in which no op conflicts with another.
fn independent(plan: &Plan, ops: &[usize]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut uses = Uses::default();
    for &op in ops {
        let conflicts = uses.add(&plan.ops[op]);
        match groups.last_mut() {
            Some(group) if !conflicts => group.push(op),
            _ => {
                groups.push(vec![op]);
                uses = Uses::default();
                uses.add(&plan.ops[op]);
            }
        }
    }
    groups
}

/// `ops`, in order, cut into command buffers so that ops that can run at once do.
///
/// A barrier in a command buffer waits for every op before it, so of a group of independent ops,
/// each that has a barrier waits for the others. One barrier before a command buffer does for all
/// the buffers it uses. That costs the device a few microseconds, so a group starts a command
/// buffer only if more than one of its ops would have a barrier.
pub fn command_buffers(plan: &Plan, ops: &[usize]) -> Vec<Vec<usize>> {
    let mut batches = vec![Vec::new()];
    let mut uses = Uses::default();
    for group in independent(plan, ops) {
        let barriers = group.iter().filter(|&&op| uses.add(&plan.ops[op])).count();
        if barriers > 1 {
            batches.push(Vec::new());
            uses = Uses::default();
            for &op in &group {
                uses.add(&plan.ops[op]);
            }
        }
        batches.last_mut().expect("never empty").extend(group);
    }
    batches
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attachment, Resource, Workgroups};

    /// The command buffers of dispatches that each read and write the buffers given.
    fn batches(dispatches: &[(&[usize], &[usize])]) -> Vec<Vec<usize>> {
        let dispatch = |(reads, writes): &(&[usize], &[usize])| Op::Dispatch {
            kernel: 0,
            attachments: (writes.iter().map(|&buffer| Attachment::Write { buffer }))
                .chain(reads.iter().map(|&id| Attachment::Read {
                    resource: Resource::Buffer { id },
                }))
                .collect(),
            workgroups: Workgroups { x: 1, y: 1, z: 1 },
        };
        let plan = Plan {
            constants: vec![],
            buffers: vec![],
            kernels: vec![],
            ops: dispatches.iter().map(dispatch).collect(),
            inputs: vec![],
            outputs: vec![],
        };
        command_buffers(&plan, &(0..dispatches.len()).collect::<Vec<_>>())
    }

    #[test]
    fn updates_of_buffers_read_before_share_one_barrier() {
        let step: [(&[usize], &[usize]); 3] = [(&[0, 1], &[2]), (&[2], &[0]), (&[2], &[1])];
        assert_eq!(batches(&step), vec![vec![0], vec![1, 2]]);
    }

    #[test]
    fn a_chain_is_one_command_buffer() {
        let chain: [(&[usize], &[usize]); 3] = [(&[0], &[1]), (&[1], &[2]), (&[2], &[0])];
        assert_eq!(batches(&chain), vec![vec![0, 1, 2]]);
    }

    #[test]
    fn readers_of_one_result_already_share_its_barrier() {
        let fan: [(&[usize], &[usize]); 3] = [(&[0], &[1]), (&[1], &[2]), (&[1], &[3])];
        assert_eq!(batches(&fan), vec![vec![0, 1, 2]]);
    }
}
