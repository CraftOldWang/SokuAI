import { CombatAudit } from '../../analyzers/combat-audit.ts';
import { ObserverHub } from '../../analyzers/observer.ts';
import { ForensicExtension } from './forensic-extension.ts';
import { ForensicObserver } from './forensics-core.ts';
export { newAudit, auditStep, CombatAudit } from '../../analyzers/combat-audit.ts';

export function matchAudits() {
  const combat = new CombatAudit();
  const forensic = new ForensicObserver();
  const extension = new ForensicExtension();
  const hub = new ObserverHub([combat, forensic, extension]);
  return { hub, combat, forensic, extension };
}
