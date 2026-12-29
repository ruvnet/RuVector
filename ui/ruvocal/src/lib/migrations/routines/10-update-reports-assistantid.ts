import { collections } from "$lib/server/database";
import type { Migration } from ".";
import { ObjectId } from "mongodb";
import type { Report } from "$lib/types/Report";

const migration: Migration = {
	_id: new ObjectId("000000000000000000000010"),
	name: "Update reports with assistantId to use contentId",
	up: async () => {
		// Per-document update instead of an aggregation-pipeline update: the RVF store
		// does not support pipeline updates (it applied the array as a replacement document).
		const reports = await collections.reports
			.find({ assistantId: { $exists: true, $ne: null } })
			.toArray();
		for (const report of reports) {
			const { assistantId } = report as typeof report & { assistantId?: unknown };
			await collections.reports.updateOne(
				{ _id: report._id },
				{
					$set: { object: "assistant", contentId: assistantId as Report["contentId"] },
					$unset: { assistantId: "" },
				}
			);
		}
		return true;
	},
};

export default migration;
