/**
 * The radius that a model was trained with. The server does not know it, so the New run form
 * sends it: 150 for a VisiumSpot weight of CIFM/CIFM (spots about 100 um apart), 20 for the others
 * (cells about 20 um apart). See cedana/designs/singlomer-cifm-weights.org, "The check of 1 weight".
 */
export function defaultRadius(model: string): number {
  return /visiumspot/i.test(model) ? 150 : 20
}
