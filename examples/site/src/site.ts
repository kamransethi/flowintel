export interface ChecklistItem {
  label: string;
  done: boolean;
}

export function launchChecklist(): ChecklistItem[] {
  return [
    { label: "Review release notes", done: false },
    { label: "Verify documentation links", done: false },
    { label: "Name rollback owner", done: false },
  ];
}

export function roadmapStatus(completed: number, total: number): string {
  return total === 0 ? "no milestones" : `${completed}/${total} milestones`;
}
