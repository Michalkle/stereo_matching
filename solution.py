"""Stereo matching."""
import numpy as np
from scipy.signal import convolve2d


class Solution:
    def __init__(self):
        pass

    @staticmethod
    def ssd_distance(left_image: np.ndarray,
                     right_image: np.ndarray,
                     win_size: int,
                     dsp_range: int) -> np.ndarray:
        """Compute the SSDD distances tensor.

        Args:
            left_image: Left image of shape: HxWx3, and type np.double64.
            right_image: Right image of shape: HxWx3, and type np.double64.
            win_size: Window size odd integer.
            dsp_range: Half of the disparity range. The actual range is
            -dsp_range, -dsp_range + 1, ..., 0, 1, ..., dsp_range.

        Returns:
            A tensor of the sum of squared differences for every pixel in a
            window of size win_size X win_size, for the 2*dsp_range + 1
            possible disparity values. The tensor shape should be:
            HxWx(2*dsp_range+1).
        """
        num_of_rows, num_of_cols = left_image.shape[0], left_image.shape[1]
        disparity_values = range(-dsp_range, dsp_range+1)
        ssdd_tensor = np.zeros((num_of_rows,
                                num_of_cols,
                                len(disparity_values)))
        """INSERT YOUR CODE HERE"""

        ssdd_accum = np.copy(ssdd_tensor)

        kernel = np.ones((win_size, win_size))

        for ch in range(3):

            # extract the current color channel
            Lc = left_image[:, :, ch]
            Rc = right_image[:, :, ch]

            # scan all disparity values
            for disp in disparity_values:
                disp_idx = disp + dsp_range

                # pad right image channel in x-direction
                pad_size = abs(disp)
                Rc_padded = np.pad(Rc, ((0, 0), (pad_size, pad_size)))

                # shift the padded right channel
                Rc_shifted = np.roll(Rc_padded, -disp, axis=1)

                # crop back to original width
                Rc_shifted = Rc_shifted[:, pad_size:pad_size + num_of_cols]

                # squared difference between left and shifted right channel
                diff_sq = (Lc - Rc_shifted) ** 2

                # windowed SSD via convolution
                ssdd_accum[:, :, disp_idx] = convolve2d(
                    diff_sq, kernel, boundary='fill', mode='same'
                )

            # add the accumulated channel cost to the final tensor
            ssdd_tensor += ssdd_accum

        ssdd_tensor -= ssdd_tensor.min()
        ssdd_tensor /= ssdd_tensor.max()
        ssdd_tensor *= 255.0
        return ssdd_tensor

    @staticmethod
    def naive_labeling(ssdd_tensor: np.ndarray) -> np.ndarray:
        """Estimate a naive depth estimation from the SSDD tensor.

        Args:
            ssdd_tensor: A tensor of the sum of squared differences for every
            pixel in a window of size win_size X win_size, for the
            2*dsp_range + 1 possible disparity values.

        Evaluate the labels in a naive approach. Each value in the
        result tensor should contain the disparity matching minimal ssd (sum of
        squared difference).

        Returns:
            Naive labels HxW matrix.
        """
        # you can erase the label_no_smooth initialization.
        label_no_smooth = np.zeros((ssdd_tensor.shape[0], ssdd_tensor.shape[1]))
        """INSERT YOUR CODE HERE"""
        # ssdd_tensor shape: H × W × (2*dsp_range+1)
        label_no_smooth = np.argmin(ssdd_tensor, axis=2)
        return label_no_smooth

    @staticmethod
    def dp_grade_slice(c_slice: np.ndarray, p1: float, p2: float) -> np.ndarray:
        """Calculate the scores matrix for slice c_slice.

        Calculate the scores slice which for each column and disparity value
        states the score of the best route. The scores slice is of shape:
        (2*dsp_range + 1)xW.

        Args:
            c_slice: A slice of the ssdd tensor.
            p1: penalty for taking disparity value with 1 offset.
            p2: penalty for taking disparity value more than 2 offset.
        Returns:
            Scores slice which for each column and disparity value states the
            score of the best route.
        """
        num_labels, num_of_cols = c_slice.shape[0], c_slice.shape[1]
        l_slice = np.zeros((num_labels, num_of_cols))

        l_slice[:, 0] = c_slice[:, 0]
        """INSERT YOUR CODE HERE"""

        for col in range(1, num_of_cols):
            prev_costs = l_slice[:, col - 1]
            prev_min = prev_costs.min()

            # Option A — staying at the same disparity
            stay_cost = c_slice[:, col] + prev_costs - prev_min

            # Option B — shifting disparity by +1
            prev_plus = np.insert(prev_costs[:-1], 0, np.inf)
            shift_plus_cost = c_slice[:, col] + prev_plus + p1 - prev_min

            # Option C — shifting disparity by -1
            prev_minus = np.insert(prev_costs[1:], num_labels - 1, np.inf)
            shift_minus_cost = c_slice[:, col] + prev_minus + p1 - prev_min

            # Option D — any larger jump (disparity difference ≥ 2)
            big_jump_cost = c_slice[:, col] + prev_min + p2 - prev_min

            # Combine all candidates
            combined = np.minimum(
                np.minimum(stay_cost, shift_plus_cost),
                np.minimum(shift_minus_cost, big_jump_cost)
            )

            l_slice[:, col] = combined

        return l_slice

    def dp_labeling(self,
                    ssdd_tensor: np.ndarray,
                    p1: float,
                    p2: float) -> np.ndarray:
        """Estimate a depth map using Dynamic Programming.

        (1) Call dp_grade_slice on each row slice of the ssdd tensor.
        (2) Store each slice in a corresponding l tensor (of shape as ssdd).
        (3) Finally, for each pixel in l (along each row and column), choose
        the best disparity value. That is the disparity value which
        corresponds to the lowest l value in that pixel.

        Args:
            ssdd_tensor: A tensor of the sum of squared differences for every
            pixel in a window of size win_size X win_size, for the
            2*dsp_range + 1 possible disparity values.
            p1: penalty for taking disparity value with 1 offset.
            p2: penalty for taking disparity value more than 2 offset.
        Returns:
            Dynamic Programming depth estimation matrix of shape HxW.
        """
        l = np.zeros_like(ssdd_tensor)
        """INSERT YOUR CODE HERE"""

        for r in range(ssdd_tensor.shape[0]):
            c_slice = ssdd_tensor[r, :, :].T      # shape: D × W
            l[r, :, :] = self.dp_grade_slice(c_slice, p1, p2).T  # back to W × D

        # choose best disparity (label) per pixel
        return self.naive_labeling(l)

    def extract_slice_per_diag_dir(self, ssdd_tensor: np.ndarray, direction: int,
                                   start_r: int, start_c: int):
        """
        Extract a diagonal slice of the SSDD tensor given a direction and starting pixel.

        Directions handled here: 2, 4, 6, 8 (the diagonal directions)
        Returns:
            slice_data  : (D × slice_length)
            row_idx     : row indices used
            col_idx     : column indices used
        """

        H, W, D = ssdd_tensor.shape

        # Build row/column index sequences based on direction
        if direction == 2:  # ↘ going down-right
            r_seq = np.arange(start_r, H)
            c_seq = np.arange(start_c, W)

        elif direction == 4:  # ↙ going down-left
            r_seq = np.arange(start_r, H)
            c_seq = np.arange(start_c, -1, -1)

        elif direction == 6:  # ↖ going up-left
            r_seq = np.arange(start_r, -1, -1)
            c_seq = np.arange(start_c, -1, -1)

        elif direction == 8:  # ↗ going up-right
            r_seq = np.arange(start_r, -1, -1)
            c_seq = np.arange(start_c, W)

        # diagonal length = min(#rows, #cols)
        diag_len = min(len(r_seq), len(c_seq))
        r_seq = r_seq[:diag_len]
        c_seq = c_seq[:diag_len]

        # extract slice (D × diag_len)
        slice_data = ssdd_tensor[r_seq, c_seq, :].T

        return slice_data, r_seq, c_seq

    def dp_losses_per_dir(self, ssdd_tensor: np.ndarray, p1: float, p2: float, direction: int):
        """
        Compute directional DP losses for a specific SGM direction.
        Directions:
            1 →, 3 ↓, 5 ←, 7 ↑
            2,4,6,8 diagonal directions
        """
        H, W, D = ssdd_tensor.shape
        result = np.zeros_like(ssdd_tensor)

        # ----- Horizontal left → right (dir 1) -----
        if direction == 1:
            for r in range(H):
                slice_row = ssdd_tensor[r, :, :].T  # D × W
                result[r, :, :] = self.dp_grade_slice(slice_row, p1, p2).T

        # ----- Vertical top → bottom (dir 3) -----
        elif direction == 3:
            for c in range(W):
                slice_col = ssdd_tensor[:, c, :].T  # D × H
                result[:, c, :] = self.dp_grade_slice(slice_col, p1, p2).T

        # ----- Horizontal right → left (dir 5) -----
        elif direction == 5:
            for r in range(H):
                slice_row = ssdd_tensor[r, :, :].T
                scored = self.dp_grade_slice(np.flip(slice_row, axis=1), p1, p2).T
                result[r, :, :] = np.flip(scored, axis=0)

        # ----- Vertical bottom → top (dir 7) -----
        elif direction == 7:
            for c in range(W):
                slice_col = ssdd_tensor[:, c, :].T
                scored = self.dp_grade_slice(np.flip(slice_col, axis=1), p1, p2).T
                result[:, c, :] = np.flip(scored, axis=0)

        # ----- Diagonal directions (2,4,6,8) -----
        else:
            # starting on top row
            start_row, start_col = 0, 0
            if direction in (2, 4):  # downward diagonals
                # Vary starting column across top row
                for sc in range(W):
                    slice_diag, r_idx, c_idx = self.extract_slice_per_diag_dir(
                        ssdd_tensor, direction, start_row, sc)
                    result[r_idx, c_idx, :] = self.dp_grade_slice(slice_diag, p1, p2).T

                # Vary starting row down leftmost or rightmost column
                edge_col = 0 if direction == 2 else W - 1
                for sr in range(1, H):
                    slice_diag, r_idx, c_idx = self.extract_slice_per_diag_dir(
                        ssdd_tensor, direction, sr, edge_col)
                    result[r_idx, c_idx, :] = self.dp_grade_slice(slice_diag, p1, p2).T

            else:  # direction in (6, 8): upward diagonals
                start_row = H - 1
                # varying columns along bottom row
                for sc in (range(W - 1, -1, -1) if direction == 6 else range(W)):
                    slice_diag, r_idx, c_idx = self.extract_slice_per_diag_dir(
                        ssdd_tensor, direction, start_row, sc)
                    result[r_idx, c_idx, :] = self.dp_grade_slice(slice_diag, p1, p2).T

                # varying rows along right or left column
                edge_col = W - 1 if direction == 6 else 0
                row_range = range(H - 2, -1, -1)
                for sr in row_range:
                    slice_diag, r_idx, c_idx = self.extract_slice_per_diag_dir(
                        ssdd_tensor, direction, sr, edge_col)
                    result[r_idx, c_idx, :] = self.dp_grade_slice(slice_diag, p1, p2).T

        return result

    def dp_labeling_per_direction(self,
                                  ssdd_tensor: np.ndarray,
                                  p1: float,
                                  p2: float) -> dict:
        """Return a dictionary of directions to a Dynamic Programming
        etimation of depth.

        For each direction in 1, ..., 8, calculate scores tensors
        according to dp_grade_slice and the method which allows you to
        extract slices along each direction.

        You may use helper methods (functions) that you write on your own.
        We found `np.diagonal` to be very helpful to extract diagonal slices.
        `np.unravel_index` might be helpful if you're thinking in MATLAB
        notations: it's the ind2sub equivalent.

        Args:
            ssdd_tensor: A tensor of the sum of squared differences for
            every pixel in a window of size win_size X win_size, for the
            2*dsp_range + 1 possible disparity values.
            p1: penalty for taking disparity value with 1 offset.
            p2: penalty for taking disparity value more than 2 offset.

        Returns:
            Dictionary int->np.ndarray which maps each direction to the
            corresponding dynamic programming estimation of depth based on
            that direction.
        """
        num_of_directions = 8
        l = np.zeros_like(ssdd_tensor)
        direction_to_slice = {}
        """INSERT YOUR CODE HERE"""

        for direction in range(1, num_of_directions + 1):
            # compute directional DP loss volume
            loss_tensor = self.dp_losses_per_dir(ssdd_tensor, p1, p2, direction)

            # extract labels using naive winner-take-all
            labels_dir = self.naive_labeling(loss_tensor)

            # store result in dictionary
            direction_to_slice[direction] = labels_dir
        return direction_to_slice

    def sgm_labeling(self, ssdd_tensor: np.ndarray, p1: float, p2: float):
        """Estimate the depth map according to the SGM algorithm.

        For each direction in 1, ..., 8, calculate scores tensors
        according to dp_grade_slice and the method which allows you to
        extract slices along each direction.

        You may use helper methods (functions) that you write on your own.
        We found `np.diagonal` to be very helpful to extract diagonal slices.
        `np.unravel_index` might be helpful if you're thinking in MATLAB
        notations: it's the ind2sub equivalent.

        Args:
            ssdd_tensor: A tensor of the sum of squared differences for
            every pixel in a window of size win_size X win_size, for the
            2*dsp_range + 1 possible disparity values.
            p1: penalty for taking disparity value with 1 offset.
            p2: penalty for taking disparity value more than 2 offset.

        Returns:
            Semi-Global Mapping depth estimation matrix of shape HxW.
        """
        num_of_directions = 8
        l = np.zeros_like(ssdd_tensor)
        """INSERT YOUR CODE HERE"""

        for direction in range(1, 9):
            l += self.dp_losses_per_dir(ssdd_tensor, p1, p2, direction)

        # average over all directions
        l /= num_of_directions

        return self.naive_labeling(l)
