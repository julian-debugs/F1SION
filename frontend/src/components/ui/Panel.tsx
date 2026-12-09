import { forwardRef, type HTMLAttributes } from 'react';
import { twMerge } from 'tailwind-merge';

/**
 * The single glass panel shell (see `.glass` in index.css). Surface only:
 * layout (flex, height, grid span) comes in through `className`.
 * `strong` is the floating-layer tier for modals and popovers.
 */
export const Panel = forwardRef<HTMLDivElement, HTMLAttributes<HTMLDivElement> & { strong?: boolean }>(
  function Panel({ strong = false, className, ...rest }, ref) {
    return (
      <div
        ref={ref}
        className={twMerge(strong ? 'glass-strong' : 'glass', 'rounded-2xl', className)}
        {...rest}
      />
    );
  },
);
